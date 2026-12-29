from .encoder import (
    CallableEncoder,
    FastEmbedEncoder,
    HashEmbeddingEncoder,
    OpenAIEmbeddingEncoder,
    SentenceTransformersEncoder,
    TextEncoder,
    TransformersEncoder,
)
from .online_cluster import OnlineSemanticClusterer
from .registry import ENCODER_REGISTRY, create_encoder, list_encoders, register_encoder

# Register built-in encoders (GPTCache-style pluggable backends)
register_encoder("hash")(HashEmbeddingEncoder)
register_encoder("transformers")(TransformersEncoder)
register_encoder("sentence_transformers")(SentenceTransformersEncoder)
register_encoder("fastembed")(FastEmbedEncoder)
register_encoder("openai")(OpenAIEmbeddingEncoder)

__all__ = [
    "CallableEncoder",
    "ENCODER_REGISTRY",
    "FastEmbedEncoder",
    "HashEmbeddingEncoder",
    "OnlineSemanticClusterer",
    "OpenAIEmbeddingEncoder",
    "SentenceTransformersEncoder",
    "TextEncoder",
    "TransformersEncoder",
    "create_encoder",
    "list_encoders",
    "register_encoder",
]
