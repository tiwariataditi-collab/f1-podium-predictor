class F1PipelineError(Exception):
    pass

class DataValidationError(F1PipelineError):
    pass


class ModelNotFoundError(F1PipelineError):
    pass


class LeakageError(F1PipelineError):
    pass


class InferenceError(F1PipelineError):
    pass