"""
Adds the QodeApplications directories the XR workflow imports from (hermitian-XRCC, XRbase, StateSpaceOptimizer,
density_providers, Be-states and this mains directory) to sys.path, so that only Qode and hummr's build directory
(the pybind module) have to be on PYTHONPATH.  Imported first by the workflow modules.
"""
import os
import sys

QA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _d in ("hermitian-XRCC/mains", "hermitian-XRCC", "XRbase", "StateSpaceOptimizer", "density_providers", "Be-states"):
    if os.path.join(QA, _d) not in sys.path:
        sys.path.append(os.path.join(QA, _d))
