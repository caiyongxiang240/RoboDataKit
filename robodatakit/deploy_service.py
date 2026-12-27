"""Serve verified policy versions and exchange one active release per process."""

import os
import secrets
from threading import Lock
from typing import Annotated, Optional

import numpy as np

from . import deployment
from .batch_store import SHA


class _Activation:
    """Keep one verified release alive until all requests that captured it finish."""

    def __init__(self, store, version, backend):
        self.release = deployment.load_release(store, version, backend=backend)
        self.version = self.release.manifest["id"]
        if self.version != version:
            raise ValueError("the loaded release does not match the requested version")
        for key in ("stream_id", "weights_sha256"):
            identifier = self.release.manifest.get(key)
            if not isinstance(identifier, str) or not SHA.fullmatch(identifier):
                raise ValueError(f"invalid release metadata for {key}")
        self.schema = self.release.manifest["schema"]
        self.inputs, self.output = deployment.signature(self.release.manifest)

    def observation(self, data):
        """Convert raw inputs into contiguous batch-one tensors in training camera order."""
        if data.model_fields_set - {"expected_version"} != self.inputs.keys():
            raise ValueError("the supplied observations differ from the active input contract")
        inputs = {"state": np.asarray(data.state, dtype=np.float32)[None]}
        if "rgb" in self.inputs:
            cameras = self.schema["cameras"]
            if data.rgb is None or set(data.rgb) != set(cameras):
                raise ValueError("expected all named camera views")
            views = np.asarray([data.rgb[key] for key in cameras], dtype=np.uint8)
            inputs["rgb"] = np.ascontiguousarray(views.transpose(0, 3, 1, 2))[None]
        if "noise" in self.inputs:
            inputs["noise"] = np.asarray(data.noise, dtype=np.float32)[None]
        for key, spec in self.inputs.items():
            deployment.check_tensor(key, inputs[key], spec)
        return inputs


def create_app(store, version, *, backend="onnx", admin_token=None):
    """Warm one verified release before accepting requests. Switching requires a bearer token."""
    from fastapi import Depends, FastAPI, HTTPException
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from fastapi.security import HTTPBearer
    from pydantic import BaseModel, ConfigDict, Field

    if not isinstance(version, str) or not SHA.fullmatch(version):
        raise ValueError("provide a complete release identifier")
    if backend not in ("onnx", "tensorrt"):
        raise ValueError("choose onnx or tensorrt")
    if admin_token is not None and (
        not isinstance(admin_token, str)
        or not admin_token
        or not all("!" <= c <= "~" for c in admin_token)
    ):
        raise ValueError("provide a nonempty bearer token using visible ASCII characters")

    release_id = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", min_length=64, max_length=64)]
    pixel = Annotated[int, Field(ge=0, le=255)]

    class Observation(BaseModel):
        model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
        state: list[list[float]]
        rgb: Optional[dict[str, list[list[list[pixel]]]]] = None
        noise: Optional[list[list[float]]] = None
        expected_version: Optional[release_id] = None

    class Switch(BaseModel):
        model_config = ConfigDict(strict=True, extra="forbid")
        version: release_id
        expected_version: release_id

    class ActiveVersion(BaseModel):
        version: release_id
        backend: str

    class Health(ActiveVersion):
        status: str
        model: str
        policy_schema: dict = Field(alias="schema")
        stream_id: release_id
        weights_sha256: release_id

    class Prediction(ActiveVersion):
        action: list[list[float]]

    class SwitchResult(ActiveVersion):
        previous_version: release_id

    active = _Activation(store, version, backend)
    lock = Lock()
    app = FastAPI(title="RoboDataKit policy inference", version="2.2.0")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Request bodies can include full camera frames and nonfinite JSON numbers.
        return JSONResponse(status_code=422, content={"detail": "Invalid request fields or values."})

    @app.get("/health", response_model=Health)
    def health():
        """Read the active release and its raw input contract."""
        with lock:
            current = active
        fields = ("schema", "model", "stream_id", "weights_sha256")
        return dict(
            status="ready",
            version=current.version,
            backend=backend,
            **{key: current.release.manifest[key] for key in fields},
        )

    @app.post("/predict", response_model=Prediction)
    def predict(data: Observation):
        """Predict one action sequence in the training action units.

        Supply state rows from oldest to newest and one red, green, blue (RGB) image
        per camera as rows of pixels. Diffusion policies require an initial noise
        matrix with one row per action step. An expected version pins the prediction
        to a particular release. The response identifies the release that ran.
        """
        with lock:
            current = active
        if "expected_version" in data.model_fields_set and data.expected_version is None:
            raise HTTPException(422, "A supplied version must be a complete release identifier.")
        if data.expected_version is not None and data.expected_version != current.version:
            raise HTTPException(409, "The expected release is no longer active.")
        try:
            with np.errstate(over="ignore"):
                inputs = current.observation(data)
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(422, "Invalid observation for the active release.") from None
        try:
            result = current.release.predict(inputs)
            deployment.check_tensor("action", result, current.output)
        except Exception:
            raise HTTPException(503, "The policy could not produce a valid action sequence.") from None
        return dict(version=current.version, backend=backend, action=result[0].tolist())

    @app.post("/switch", response_model=SwitchResult)
    def switch(data: Switch, credentials=Depends(HTTPBearer(auto_error=False))):
        """Activate a local release if the expected version remains current.

        Use the administrator bearer token and the full release identifiers. To
        roll back, supply the earlier release as the target and the active one as
        the expected version. Each candidate must pass the same startup checks.
        """
        nonlocal active
        if admin_token is None:
            raise HTTPException(403, "Release switching is disabled.")
        if credentials is None or not secrets.compare_digest(
            credentials.credentials.encode(), admin_token.encode()
        ):
            raise HTTPException(401, "Invalid bearer token.", headers={"WWW-Authenticate": "Bearer"})
        with lock:
            previous = active
            if previous.version != data.expected_version:
                raise HTTPException(409, "The expected release is no longer active.")

        # Load and verify without blocking predictions. No request can supply a path or upload code.
        try:
            candidate = _Activation(store, data.version, backend)
        except FileNotFoundError:
            raise HTTPException(404, "Release not found.") from None
        except Exception:
            raise HTTPException(422, "Release verification failed.") from None
        if previous.schema != candidate.schema or previous.inputs != candidate.inputs:
            raise HTTPException(409, "Incompatible observation or action contract.")
        with lock:
            # Identity detects a concurrent rollback to the same version.
            if active is not previous:
                raise HTTPException(409, "The active release changed during verification.")
            active = candidate
        return dict(version=data.version, backend=backend, previous_version=previous.version)

    return app


def serve(store, version, *, backend="onnx", host="127.0.0.1", port=8000):
    """Serve one process. Set ROBODATAKIT_ADMIN_TOKEN to enable version changes."""
    import uvicorn

    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("choose a TCP port between 1 and 65535")
    app = create_app(
        store, version, backend=backend, admin_token=os.environ.get("ROBODATAKIT_ADMIN_TOKEN")
    )
    uvicorn.run(app, host=host, port=port, workers=1)
