"""Normalised representation of a sensor sequence, independent of the source format."""
from dataclasses import dataclass, field


@dataclass
class AssetRef:
    kind: str          # pcd | camera_image | ortho_image | height_map
    url: str | None    # base URL with any query (credentials) removed; used only for provenance
    note: str | None = None

    def public(self) -> dict:
        from .urls import describe
        return {"kind": self.kind, **(describe(self.url) if self.url else {})}


@dataclass
class Pose:
    position: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]


@dataclass
class CameraCal:
    name: str
    row: int | None    # optional layout hint in the Segments.ai format; real samples often leave it unset
    col: int | None
    K: list[list[float]] | None
    t_cam_in_ego: tuple[float, float, float] | None
    q_cam_in_ego: tuple[float, float, float, float] | None
    convention: str
    convention_declared: bool
    distortion_model: str | None
    distortion: dict[str, float]
    display_rotation: float | None = None

    def signature(self) -> str:
        return repr((self.K, self.t_cam_in_ego, self.q_cam_in_ego, self.convention, self.distortion_model,
                     sorted(self.distortion.items())))


@dataclass
class CameraImage:
    cal: CameraCal
    asset: AssetRef


@dataclass
class Frame:
    index: int
    name: str | None
    timestamp: float | int | str | None
    pcd: AssetRef
    pcd_type: str
    ego: Pose | None
    default_z: float | None
    cameras: list[CameraImage] = field(default_factory=list)


@dataclass
class OrthoImage:
    index: int
    asset: AssetRef
    corners: dict
    height_map: dict | None          # {encoding, offset, scale}
    height_asset: AssetRef | None


@dataclass
class NormalizedSequence:
    source_format: str
    sample: dict                     # uuid, name, created_at, priority, metadata (allow-listed)
    frames: list[Frame]
    ortho: list[OrthoImage]
