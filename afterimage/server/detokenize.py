"""Incrementally decode the completion tokens sent over SSE."""
from __future__ import annotations


class CompletionDecoder:
    def __init__(self, tokenizer):
        self.tokens: list[int] = []
        self._tokenizer = tokenizer
        self._pieces: list[str] = []
        self._cleanup = getattr(tokenizer, "clean_up_tokenization_spaces", False)
        self._backend = getattr(tokenizer, "backend_tokenizer", None)
        self._stream = None
        if self._backend is not None and not self._cleanup:
            try:
                from tokenizers.decoders import DecodeStream
            except ImportError:
                pass
            else:
                self._stream = DecodeStream(skip_special_tokens=True)

    def _decoded_text(self) -> str:
        return (self._tokenizer.decode(self.tokens, skip_special_tokens=True)
                if self.tokens else "")

    def _suffix(self, text: str, *, pending: bool = False) -> str:
        emitted = "".join(self._pieces)
        if pending and emitted.startswith(text):
            return ""
        if not text.startswith(emitted):
            raise ValueError("tokenizer changed text that was already streamed")
        return text[len(emitted):]

    def add(self, token_id: int) -> str:
        self.tokens.append(token_id)
        if self._stream is not None:
            delta = self._stream.step(self._backend, token_id) or ""
        else:
            # The final replacement characters may disappear after more UTF-8
            # bytes arrive. Space cleanup can also rewrite the unfinished word.
            stable = self._decoded_text().rstrip("\ufffd")
            if self._cleanup:
                stable = stable[:max(0, stable.rfind(" "))]
            delta = self._suffix(stable, pending=True)
        if delta:
            self._pieces.append(delta)
        return delta

    def finish(self) -> str:
        """Flush any remaining text, including a genuinely incomplete final character."""
        return self._suffix(self._decoded_text())
