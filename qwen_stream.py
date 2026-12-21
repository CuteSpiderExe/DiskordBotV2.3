"""Keep the 12 Hz CustomVoice decoder's left context across streamed audio."""

import numpy as np


CHUNK_FRAMES = 12
CONTEXT_FRAMES = 96


def decode_chunks(speech_tokenizer, chunks, *, context_frames=CONTEXT_FRAMES):
    """Decode (codes[frames, 16], timing) pairs and emit only new mono samples."""
    import torch

    if not isinstance(context_frames, int) or context_frames < 0:
        raise ValueError("Invalid decoder context length")
    stride = speech_tokenizer.get_decode_upsample_rate()
    rate = speech_tokenizer.get_output_sample_rate()
    if stride != 1920 or rate != 24000:
        raise ValueError("Expected Qwen 12 Hz audio codes at 24 kHz")

    history = None
    for codes, timing in chunks:
        if codes.ndim != 2 or codes.shape[1] != 16 or not len(codes):
            raise ValueError("Expected nonempty Qwen codes of shape (frames, 16)")
        window = codes if history is None else torch.cat((history, codes), dim=0)
        # Beyond 300 frames the tokenizer itself splits the window and resets
        # its left context to 25 frames. Here a full window is only 96 + 12.
        if len(window) > 300:
            raise ValueError("Decoder window exceeds the tokenizer chunk size")
        waves, sample_rate = speech_tokenizer.decode({"audio_codes": window[None]})
        if sample_rate != rate or len(waves) != 1:
            raise ValueError("Unexpected Qwen decoder sample rate or batch size")
        mono = np.asarray(waves[0], dtype=np.float32)
        if mono.shape != (len(window) * stride,):
            raise ValueError("Unexpected Qwen decoder sample count")
        # The decoder is causal. Reusing codes gives attention and convolutions
        # their history without replaying, blending or dropping any samples.
        history = window[-context_frames:] if context_frames else None
        yield mono[-len(codes) * stride:], rate, timing


def _codec_generator(model):
    # Only the pinned version exposes the private preparation API we use.
    if not hasattr(type(model), "_prepare_generation_custom"):
        return None
    import faster_qwen3_tts as faster

    if getattr(faster, "__version__", None) != "0.5.4" or not isinstance(model, faster.FasterQwen3TTS):
        return None
    from faster_qwen3_tts.streaming import fast_generate_streaming
    return fast_generate_streaming


def stream_custom_voice(model, *, text, speaker, language, instruct, **generation):
    """Choose a decoder before starting the one generation for this utterance."""
    generate = _codec_generator(model)
    inputs = dict(text=text, language=language, speaker=speaker, instruct=instruct,
                  non_streaming_mode=True)
    if generate is None:
        return model.generate_custom_voice_streaming(**inputs, chunk_size=CHUNK_FRAMES, **generation)

    # Match FasterQwen3TTS.generate_custom_voice_streaming in 0.5.4, including
    # validation, the smaller model's instruction handling and graph reuse.
    base = model.model
    if base.model.tts_model_type != "custom_voice":
        raise ValueError("Loaded model does not support custom voice generation")
    base._validate_languages([language])
    base._validate_speakers([speaker])
    if base.model.tts_model_size == "0b6":
        inputs["instruct"] = None

    m, talker, config, embeds, mask, trailing, pad = model._prepare_generation_custom(**inputs)
    chunks = generate(
        talker=talker, config=config, talker_input_embeds=embeds, attention_mask=mask,
        trailing_text_hiddens=trailing, tts_pad_embed=pad,
        predictor_graph=model.predictor_graph, talker_graph=model.talker_graph,
        chunk_size=CHUNK_FRAMES, **generation)
    return decode_chunks(m.speech_tokenizer, chunks)
