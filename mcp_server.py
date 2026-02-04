#!/usr/bin/env python3
"""
mcp_server.py - MCP Server with RAG Tools

Exposes MCP tools for document search, listing, and reading.
Uses stdio transport for subprocess communication.
"""

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()

# Configuration - resolve paths for security
DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()
CHROMA_DB_PATH = Path(os.getenv("CHROMA_DB_PATH", "./chroma_db")).resolve()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))

COLLECTION_NAME = "documents"

# Initialize server
server = Server("rag-mcp-server")

# Lazy-loaded resources
_embedder = None
_collection = None


def get_embedder() -> SentenceTransformer:
    """Lazy load the embedding model."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def get_collection():
    """Lazy load the ChromaDB collection."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(
            path=str(CHROMA_DB_PATH),
            settings=Settings(anonymized_telemetry=False)
        )
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def is_safe_path(requested_path: str) -> tuple[bool, Path | None]:
    """
    Validate that the requested path is within DATA_DIR.
    Prevents directory traversal attacks.
    Returns (is_safe, resolved_path or None).
    """
    try:
        # Resolve the path relative to DATA_DIR
        if requested_path.startswith("/"):
            # Absolute path - reject
            return False, None
        
        # Clean and resolve
        full_path = (DATA_DIR / requested_path).resolve()
        
        # Check if it's within DATA_DIR
        try:
            full_path.relative_to(DATA_DIR)
            return True, full_path
        except ValueError:
            return False, None
    except Exception:
        return False, None


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List available MCP tools."""
    return [
        Tool(
            name="search_docs",
            description="Search the document collection for relevant chunks. Returns top matching chunks with their source filenames.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant documents"
                    },
                    "k": {
                        "type": "integer",
                        "description": f"Number of results to return (default: {DEFAULT_TOP_K})",
                        "default": DEFAULT_TOP_K
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="list_docs",
            description="List all documents available in the data directory.",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),
        Tool(
            name="read_doc",
            description="Read the full content of a specific document. Only files within the data directory can be read.",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the document within the data directory"
                    }
                },
                "required": ["path"]
            }
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """Handle tool calls."""
    
    if name == "search_docs":
        return await search_docs(
            query=arguments["query"],
            k=arguments.get("k", DEFAULT_TOP_K)
        )
    elif name == "list_docs":
        return await list_docs()
    elif name == "read_doc":
        return await read_doc(path=arguments["path"])
    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def search_docs(query: str, k: int = DEFAULT_TOP_K) -> list[TextContent]:
    """Search for relevant document chunks."""
    try:
        embedder = get_embedder()
        collection = get_collection()
        
        # Generate query embedding
        query_embedding = embedder.encode([query])[0].tolist()
        
        # Search
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, 20)  # Cap at 20 for safety
        )
        
        if not results["documents"] or not results["documents"][0]:
            return [TextContent(type="text", text="No relevant documents found.")]
        
        # Format results
        output_parts = [f"Found {len(results['documents'][0])} relevant chunk(s):\n"]
        
        for i, (doc, metadata, distance) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )):
            source = metadata.get("source", "unknown")
            chunk_idx = metadata.get("chunk_index", 0)
            similarity = 1 - distance  # Convert distance to similarity
            
            output_parts.append(f"\n--- Result {i+1} ---")
            output_parts.append(f"Source: {source} (chunk {chunk_idx})")
            output_parts.append(f"Relevance: {similarity:.2%}")
            output_parts.append(f"Content:\n{doc}\n")
        
        return [TextContent(type="text", text="\n".join(output_parts))]
    
    except Exception as e:
        return [TextContent(type="text", text=f"Error searching documents: {str(e)}")]


async def list_docs() -> list[TextContent]:
    """List all documents in the data directory."""
    try:
        if not DATA_DIR.exists():
            return [TextContent(type="text", text=f"Data directory does not exist: {DATA_DIR}")]
        
        documents = []
        for ext in ["*.txt", "*.md"]:
            documents.extend(DATA_DIR.rglob(ext))
        
        if not documents:
            return [TextContent(type="text", text="No documents found in the data directory.")]
        
        output_parts = [f"Documents in {DATA_DIR}:\n"]
        for doc in sorted(documents):
            rel_path = doc.relative_to(DATA_DIR)
            size = doc.stat().st_size
            output_parts.append(f"  - {rel_path} ({size:,} bytes)")
        
        output_parts.append(f"\nTotal: {len(documents)} document(s)")
        
        return [TextContent(type="text", text="\n".join(output_parts))]
    
    except Exception as e:
        return [TextContent(type="text", text=f"Error listing documents: {str(e)}")]


async def read_doc(path: str) -> list[TextContent]:
    """Read a specific document (with path safety checks)."""
    # Security check
    is_safe, full_path = is_safe_path(path)
    
    if not is_safe:
        return [TextContent(
            type="text",
            text=f"Access denied: Path '{path}' is outside the allowed data directory."
        )]
    
    if not full_path.exists():
        return [TextContent(type="text", text=f"File not found: {path}")]
    
    if not full_path.is_file():
        return [TextContent(type="text", text=f"Not a file: {path}")]
    
    # Check extension
    if full_path.suffix.lower() not in [".txt", ".md"]:
        return [TextContent(type="text", text=f"Only .txt and .md files can be read.")]
    
    try:
        content = full_path.read_text(encoding="utf-8")
        
        # Limit content size for safety
        max_size = 50000
        if len(content) > max_size:
            content = content[:max_size] + f"\n\n[... truncated, file too large ({len(content):,} bytes) ...]"
        
        return [TextContent(
            type="text",
            text=f"=== Content of {path} ===\n\n{content}"
        )]
    
    except Exception as e:
        return [TextContent(type="text", text=f"Error reading file: {str(e)}")]


async def main():
    """Run the MCP server."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
