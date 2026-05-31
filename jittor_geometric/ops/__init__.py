'''
Author: lyy
Description: Patched: tolerate missing CUDA-only ops on Ascend NPU (aarch64)
'''
import warnings as _warnings


def _make_stub(attr):
    def _stub(*args, **kwargs):
        raise RuntimeError(f"jittor_geometric.ops.{attr} is unavailable on this backend (CUDA-only op)")
    _stub.__name__ = attr
    return _stub


def _try_import(name, attr):
    try:
        mod = __import__(__name__ + '.' + name, fromlist=[attr])
        globals()[attr] = getattr(mod, attr)
    except Exception as _e:
        _warnings.warn(f"jittor_geometric.ops: stubbed {attr} from {name}: {_e}")
        globals()[attr] = _make_stub(attr)


_try_import('aggregateWithWeight', 'aggregateWithWeight')
_try_import('cootocsc', 'cootocsc')
_try_import('cootocsr', 'cootocsr')
_try_import('toundirected', 'toUndirected')
_try_import('scatterToEdge', 'ScatterToEdge')
_try_import('edgesoftmax', 'EdgeSoftmax')
_try_import('scatterToVertex', 'ScatterToVertex')
_try_import('spmmcsr', 'SpmmCsr')
_try_import('spmmcoo', 'SpmmCoo')
_try_import('saparse_ops', 'from_nodes')
_try_import('saparse_ops', 'to_nodes')
_try_import('csctocsr', 'csctocsr')
_try_import('getweight', 'getweight')
_try_import('sampleprocessing', 'sampleprocessing')
_try_import('gpuinitco', 'gpuinitco')
