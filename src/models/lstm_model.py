# -*- coding: utf-8 -*-
"""
Optimized LSTM Language Model for Job Description Generation
===========================================================

This module contains an optimized PyTorch LSTM model for generating
job descriptions based on job titles. Features include:
- Sentence transformer embeddings for input encoding
- Cached states for improved performance
- Optimized generation with temperature and top-k sampling
"""

import logging
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
import nltk
from functools import lru_cache
import time

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    logging.info("Downloading NLTK 'punkt' tokenizer...")
    nltk.download('punkt', quiet=True)


class OptimizedLSTMLanguageModel(nn.Module):
    """Optimized LSTM Language Model with caching and performance improvements."""
    
    def __init__(self, embedding_model, decoder_vocab_size, embedding_dim=384,
                 decoder_embed_dim=256, hidden_dim=512, num_layers=2, dropout_p=0.2):
        super().__init__()

        self.title_embedding_transformer = embedding_model

        if self.title_embedding_transformer is not None:
            for param in self.title_embedding_transformer.parameters():
                param.requires_grad = False

        self.embedding_dim = embedding_dim
        self.decoder_embed_dim = decoder_embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.decoder_vocab_size = decoder_vocab_size

        self.title_to_hidden = nn.Linear(embedding_dim, hidden_dim * num_layers)
        self.title_to_cell = nn.Linear(embedding_dim, hidden_dim * num_layers)

        self.decoder_embedding = nn.Embedding(decoder_vocab_size, decoder_embed_dim)

        self.lstm_input_proj = nn.Linear(decoder_embed_dim + embedding_dim, decoder_embed_dim)
        self.dropout = nn.Dropout(dropout_p)

        self.lstm = nn.LSTM(
            input_size=decoder_embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_p if num_layers > 1 else 0
        )

        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim * 2, decoder_vocab_size)
        )

        # Cache for precomputed title embeddings and states
        self._title_embedding_cache = {}
        self._hidden_state_cache = {}

    def _compute_initial_states(self, title_embedding: torch.Tensor):
        """Compute initial LSTM states from title embedding"""
        batch_size = title_embedding.size(0)
        
        h_0_proj = self.title_to_hidden(title_embedding)
        c_0_proj = self.title_to_cell(title_embedding)
        
        h_0 = h_0_proj.view(batch_size, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        c_0 = c_0_proj.view(batch_size, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        
        return h_0, c_0

    def cache_title_embedding(self, title: str, title_embedding: torch.Tensor):
        """Cache title embedding and precomputed states"""
        with torch.no_grad():
            if title_embedding.dim() == 1:
                title_embedding = title_embedding.unsqueeze(0)
            
            # Cache the embedding
            self._title_embedding_cache[title] = title_embedding.clone()
            
            # Precompute and cache initial states
            h_0, c_0 = self._compute_initial_states(title_embedding)
            self._hidden_state_cache[title] = (h_0, c_0)

    def get_cached_states(self, title: str):
        """Get cached initial states for a title"""
        return self._hidden_state_cache.get(title), self._title_embedding_cache.get(title)

    def predict_next_token_optimized(self, title: str, title_embedding: torch.Tensor, 
                                   current_token_id_tensor: torch.Tensor, hidden_state_tuple=None):
        """Optimized version with caching and reduced operations"""
        device = next(self.parameters()).device
        
        # Try to get cached states first
        if hidden_state_tuple is None:
            cached_states, cached_embedding = self.get_cached_states(title)
            if cached_states is not None:
                hidden_state_tuple = cached_states
                title_embedding = cached_embedding
            else:
                # Cache for future use
                self.cache_title_embedding(title, title_embedding)
                hidden_state_tuple = self._hidden_state_cache[title]
                title_embedding = self._title_embedding_cache[title]

        # Ensure correct tensor shapes and device
        current_token_id_tensor = current_token_id_tensor.to(device).long()
        if current_token_id_tensor.dim() == 0:
            current_token_id_tensor = current_token_id_tensor.view(1, 1)
        elif current_token_id_tensor.dim() == 1:
            current_token_id_tensor = current_token_id_tensor.unsqueeze(0)

        # Embed the current token
        embedded_token = self.decoder_embedding(current_token_id_tensor)
        
        # Use cached title embedding
        title_expanded_for_step = title_embedding.unsqueeze(1)
        
        combined_for_step = torch.cat([embedded_token, title_expanded_for_step], dim=-1)
        lstm_input_at_step = self.lstm_input_proj(combined_for_step)

        # LSTM forward pass
        lstm_out_at_step, new_hidden_state_tuple = self.lstm(lstm_input_at_step, hidden_state_tuple)

        # Output projection
        hidden_activated_at_step = torch.relu(lstm_out_at_step)
        output_logits = self.output_projection(hidden_activated_at_step.squeeze(1))
        
        return output_logits, new_hidden_state_tuple

    def clear_cache(self):
        """Clear all cached embeddings and states"""
        self._title_embedding_cache.clear()
        self._hidden_state_cache.clear()


class ModelLoader:
    """Singleton pattern for model loading to avoid reloading."""
    
    _instance = None
    _model = None
    _word_to_idx = None
    _st_model = None
    _device = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_model_once(self, checkpoint_path, device='cpu'):
        """Load model only once and reuse"""
        if self._model is not None and self._device == device:
            return self._model, self._word_to_idx, self._st_model

        logging.info(f"Loading model for the first time on {device}")
        
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        except Exception as e:
            logging.error(f"Error loading checkpoint: {e}")
            return None, None, None

        st_name = checkpoint.get('sentence_transformer_name')
        constructor_args = checkpoint.get('constructor_args')
        word_to_idx = checkpoint.get('word_to_idx')
        model_state_dict = checkpoint.get('model_state_dict')

        if not all([st_name, constructor_args, word_to_idx, model_state_dict]):
            logging.error("Checkpoint missing required keys")
            return None, None, None

        try:
            sentence_transformer_instance = SentenceTransformer(st_name, device=device)
        except Exception as e:
            logging.error(f"Error initializing SentenceTransformer: {e}")
            return None, None, None

        # Update constructor args
        st_embedding_dim = sentence_transformer_instance.get_sentence_embedding_dimension()
        constructor_args['embedding_dim'] = st_embedding_dim
        constructor_args['decoder_vocab_size'] = len(word_to_idx)

        try:
            loaded_model = OptimizedLSTMLanguageModel(
                embedding_model=sentence_transformer_instance,
                **constructor_args
            ).to(device)
            
            loaded_model.load_state_dict(model_state_dict)
            loaded_model.eval()
            
            self._model = loaded_model
            self._word_to_idx = word_to_idx
            self._st_model = sentence_transformer_instance
            self._device = device
            
            logging.info("Model loaded and optimized successfully")
            return self._model, self._word_to_idx, self._st_model
            
        except Exception as e:
            logging.error(f"Error loading model state: {e}")
            return None, None, None


def generate_description_optimized(model, title, word_to_idx, embedding_model_st_instance,
                                 max_len=200, temperature=0.7, top_k=20, use_cache=True):
    """Optimized generation with caching and reduced computations"""
    start_time = time.time()
    
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    device = next(model.parameters()).device
    model.eval()

    # Get special token indices
    unk_idx = word_to_idx.get('<UNK>', -1)
    pad_idx = word_to_idx.get('<PAD>', -1)
    start_token_val = word_to_idx.get('__START__', -1)
    end_token_val = word_to_idx.get('__END__', -1)

    indices_to_filter_logits = [idx for idx in [unk_idx, pad_idx, start_token_val] if idx >= 0]

    # Encode title once
    with torch.no_grad():
        if isinstance(title, str):
            title_embedding = embedding_model_st_instance.encode([title], convert_to_tensor=True, device=device)
        else:
            title_embedding = title.to(device)

        if title_embedding.dim() == 1:
            title_embedding = title_embedding.unsqueeze(0)

    if start_token_val == -1:
        logging.error("Critical: '__START__' token not found in word_to_idx.")
        return "[ERROR: Missing __START__ token in vocabulary]"

    current_token_tensor = torch.tensor([[start_token_val]], device=device, dtype=torch.long)
    generated_indices = []
    hidden_state = None

    # Use optimized prediction method
    for step in range(max_len):
        if hasattr(model, 'predict_next_token_optimized'):
            logits, hidden_state = model.predict_next_token_optimized(
                title, title_embedding, current_token_tensor, hidden_state
            )
        else:
            # Fallback to original method
            logits, hidden_state = model.predict_next_token(
                title_embedding, current_token_tensor, hidden_state
            )
        
        # Optimized sampling
        if temperature <= 0:
            next_token_idx = torch.argmax(logits, dim=-1).item()
        else:
            logits = logits / temperature
            
            if top_k > 0:
                # More efficient top-k filtering
                top_k_logits, top_k_indices = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                
                # Create filtered logits tensor
                filtered_logits = torch.full_like(logits, float('-inf'))
                filtered_logits.scatter_(dim=-1, index=top_k_indices, src=top_k_logits)
                
                # Filter unwanted tokens
                for idx_to_filter in indices_to_filter_logits:
                    if 0 <= idx_to_filter < filtered_logits.size(-1):
                        filtered_logits[0, idx_to_filter] = float('-inf')
                
                # Sample from distribution
                probabilities = F.softmax(filtered_logits, dim=-1)
                next_token_idx = torch.multinomial(probabilities, 1).item()

        if next_token_idx == end_token_val:
            break

        generated_indices.append(next_token_idx)
        current_token_tensor.fill_(next_token_idx)

    # Filter and join words
    final_word_filter_indices = [idx for idx in [unk_idx, pad_idx, start_token_val, end_token_val] if idx >= 0]
    words = [idx_to_word.get(idx) for idx in generated_indices 
             if idx not in final_word_filter_indices and idx in idx_to_word]
    
    generation_time = time.time() - start_time
    logging.info(f"Generation completed in {generation_time:.3f}s")
    
    return " ".join(filter(None, words))


def generate_job_description(job_title: str, model_path: str = None) -> str:
    """Main function to generate job description from job title.
    
    Parameters
    ----------
    job_title : str
        The job title to generate description for.
    model_path : str, optional
        Path to the LSTM model checkpoint. If None, uses default path.
        
    Returns
    -------
    str
        Generated job description or None if model not available.
    """
    logging.info("Starting optimized description generation...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    if model_path is None:
        # Default path relative to project root
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        model_path = os.path.join(project_root, "models", "my_lstm_deep_for_inference.pt")

    if not os.path.exists(model_path):
        logging.error(f"Model checkpoint '{model_path}' not found.")
        logging.error("Please check models/README.md for instructions on obtaining the large model file.")
        return None

    model_loader = ModelLoader()
    model, word_to_idx, st_model = model_loader.load_model_once(model_path, device)

    if not model:
        logging.error("Failed to load the model.")
        return None

    logging.info(f"Generating description for title: '{job_title}'")
    generated_description = generate_description_optimized(
        model=model,
        title=job_title,
        word_to_idx=word_to_idx,
        embedding_model_st_instance=st_model,
        max_len=200,
        temperature=1.2,
        top_k=20,
        use_cache=True
    )
    
    logging.info(f"Generated description: {generated_description[:100]}...")
    return generated_description