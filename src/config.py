from pathlib import Path


def build_model_config(bert_model_path: Path | str) -> dict:
    """Return the architecture settings shared by teacher and student models."""
    return {
        "word_size": 50,
        "hidden_size": 256,
        "max_position": 150,
        "word_embedding_dim": 256,
        "audio_dim": 74,
        "visual_dim": 47,
        "modal_size": 3,
        "layer_norm_eps": 1e-5,
        "hidden_dropout_prob": 0.1,
        "attention_dropout_prob": 0.1,
        "num_head": 8,
        "output_attention": 0,
        "num_layer": 3,
        "output_hidden_state": 0,
        "intermediate_size": 1536,
        "num_head_modal": 8,
        "num_layer_modal": 0,
        "w_len": 81,
        "v_len": 81,
        "a_len": 81,
        "bert_model_path": str(Path(bert_model_path).resolve()),
    }

