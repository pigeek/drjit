try:
    import drjit as dr
except ImportError:
    import sys
    import pathlib
    sys.path.append(pathlib.Path(__file__).parents[1].as_posix())
    import drjit as dr

import types
import pytest
import re

array_types = []
array_packages = []

def traverse(o):
    if isinstance(o, types.ModuleType):
        if hasattr(o, 'ArrayXf'):
            array_packages.append(o)

        for o2 in o.__dict__.values():
            if isinstance(o2, type) and issubclass(o2, dr.ArrayBase) and o2 is not dr.ArrayBase:
                array_types.append(o2)

        traverse(getattr(o, 'ad', None))


for o in dr.__dict__.values():
    traverse(o)

# Metal does not support float64 — using it causes an unrecoverable abort
array_types = [a for a in array_types
               if not ('backend=metal' in a.__meta__ and 'type=float64' in a.__meta__)]


def _test_arrays(*queries, name='t'):
    """
    Helper function used to parameterize testcases over Dr.Jit array types

    Takes a list of query strings that add or remove (if prefixed with '-')
    types based on matches against the ``__meta__`` descriptor.

    For example, ``@pytest.test_arrays("is_vector", "-bool")`` parameterizes
    the subsequent test function over vector-style arrays that don't have a
    boolean dtype.

    The type argument of the subsequent testcase must be named "t"
    """

    combined = set()
    if len(queries) == 0:
        combined = set(array_types)

    for query in queries:
        query = re.split(r',\s*(?![^()]*\))', query)
        result = set(array_types)
        for entry in query:
            if len(entry) == 0:
                continue

            remove = False
            if entry[0] == '-':
                entry = entry[1:]
                remove = True

            found = set(a for a in array_types if entry in a.__meta__)
            if remove:
                result = result.difference(found)
            else:
                result = result.intersection(found)

        combined |= result

    if len(combined) == 0:
        raise Exception('Query failed')

    ids = [a.__module__ + '.' + a.__name__ for a in combined]
    def wrapped(func):
        return pytest.mark.parametrize(name, combined, ids=ids)(func)

    return wrapped

def skip_on(exception, reason, msg=None):
    from functools import wraps
    def wrapped(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except exception as e:
                m = str(e)
                c = str(e.__cause__)
                if reason in m:
                    pytest.skip(msg if msg is not None else m)
                elif reason in c:
                    pytest.skip(msg if msg is not None else c)
                else:
                    raise e

        return wrapper

    return wrapped

def _test_packages(name='p'):
    def wrapped(func):
        return pytest.mark.parametrize(name, array_packages)(func)
    return wrapped

@pytest.fixture(scope="function")
def drjit_verbose():
    level = dr.log_level()
    dr.set_log_level(dr.LogLevel.Trace)
    yield
    dr.set_log_level(level)

# The WebGPU backend only implements a subset of the types and operations. Skip
# a test instead of reporting a failure when it encounters one of the others.
_webgpu_unsupported = re.compile(
    r"WebGPU backend does not support (frozen functions|cooperative vectors|this operation)"
    r"|jit_coop_vec|unsupported operand type\(s\) for @"
    r"|module 'drjit\.webgpu(\.ad)?' has no attribute '(Texture|Event|\w*(16|64|8|f16|i8|u8)\b)"
    r"|has no attribute '(next|prev)_float(16|64)"
    r"|type \"\w*(16|64|8)\", which lacks bindings"
    r"|exceeds the limits of the device")

@pytest.hookimpl(hookwrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    outcome = yield
    e = outcome.excinfo[1] if outcome.excinfo else None
    if 'webgpu' not in pyfuncitem.nodeid:
        return
    while e is not None:
        if _webgpu_unsupported.search(str(e)):
            outcome.force_exception(pytest.skip.Exception(str(e)[:100]))
            break
        e = e.__cause__ or e.__context__

def pytest_configure():
    pytest.test_arrays = _test_arrays # type: ignore
    pytest.test_packages = _test_packages # type: ignore
    pytest.skip_on = skip_on
