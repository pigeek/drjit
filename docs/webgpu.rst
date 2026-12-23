.. _webgpu:

WebGPU
======

The *WebGPU* backend runs Dr.Jit on any GPU that supports `WebGPU
<https://www.w3.org/TR/webgpu/>`__. It serves two purposes: programs written in
C++ can run on the GPU *within a web browser*, and the desktop version makes it
possible to develop and test them without one. The backend generates `WGSL
<https://www.w3.org/TR/WGSL/>`__ and supports tracing, symbolic control flow and
automatic differentiation.

It is not part of the standard build. Types are found in ``drjit.webgpu`` and
``drjit.webgpu.ad`` once enabled, and ``dr.set_backend("webgpu")`` redirects
``drjit.auto`` to them.

Building
--------

**Desktop.** The backend uses `Dawn <https://dawn.googlesource.com/dawn>`__.
Download or build a version that provides a CMake package, and specify

.. code-block:: bash

   $ cmake -DDRJIT_ENABLE_WEBGPU=ON -DDawn_DIR=<path to Dawn>/lib/cmake/Dawn ...

Software implementations are slow, hence the backend only uses them if the
environment variable ``DRJIT_WEBGPU_ALLOW_CPU=1`` is set.

**Browser.** Compile with `Emscripten <https://emscripten.org>`__:

.. code-block:: bash

   $ emcmake cmake -DDRJIT_ENABLE_WEBGPU=ON -DDRJIT_ENABLE_PYTHON=OFF \
       -DCMAKE_CXX_FLAGS=-fwasm-exceptions ...

This uses the bindings to WebGPU that come with Emscripten. Newer ones are part
of each release of Dawn. Pass the location of ``emdawnwebgpu.port.py`` using
``-DDRJIT_EMDAWNWEBGPU_PORT=<path>``.

This produces static libraries. The program must run in a worker and needs the
linker flag ``-sJSPI=1``, since Dr.Jit suspends it while waiting for the GPU.
JavaScript can run in the meantime but may not call Dr.Jit.

Differences to other backends
-----------------------------

- There is no double and half precision arithmetic, and there are no arrays of
  8 bit integers. Creating such an array raises an exception. 64 bit integers
  are emulated.

- Atomic operations on single precision values are emulated. They repeat an
  update until no other thread interferes, which is slow when many threads
  access the same element. The derivative of :py:func:`drjit.repeat` avoids
  them; prefer it over gathering the same element many times.

- Calls are inlined, i.e., the generated code compares the instance index to
  each of the callables.

- Kernels do not depend on the size of their inputs. Literals are part of a
  kernel as usual, see :py:func:`drjit.opaque`.

- Reading data requires a round trip to the GPU, which takes several
  milliseconds in current browsers. Evaluate quantities together and transfer
  them at once.

- WGSL does not guarantee the sign of zeros and the result of operations on
  infinities and NaNs.

- Frozen functions, matrix multiplications (:py:func:`drjit.matmul`),
  cooperative vectors, textures and events are not supported yet.
