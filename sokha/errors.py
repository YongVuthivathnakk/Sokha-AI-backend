class RagError(RuntimeError):
    pass

class GenerationError(RagError):
    def __init__(self, message, code="provider_error", retryable=True):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
