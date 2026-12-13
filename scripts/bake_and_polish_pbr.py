"""
bake_and_polish_pbr.py
======================
Portable Blender Cycles PBR baking & game-engine material-polishing pipeline
for arbitrary characters and props (TRELLIS.2 -> Blender 4.2-5.3 -> Godot 4 / glTF).

Directory convention (derived dynamically relative to this script):
  <repo_root>/
    raw_3d/                  Input .glb files (<name>_high.glb + <name>_base.glb, or single <name>.glb)
    exports/<asset_name>/    Per-asset polished .glb and baked PBR PNG textures
    scripts/bake_and_polish_pbr.py

Workflow modes:
1. High-to-Low Pair Mode (`<name>_high.glb` + `<name>_base.glb` in `raw_3d/`, or `--high` + `--base`):
   - Verifies world-space AABB alignment and smooth shading.
   - Bakes OpenGL (+X/+Y/+Z) tangent-space Normal and Cycles Ambient Occlusion maps
     from high -> base.
   - Subtly multiplies AO grime into Base Color, tunes PBR Roughness/Metallic contrast,
     packs a single glTF 2.0 ORM texture (R=Occlusion, G=Roughness, B=Metallic), and
     exports `exports/<name>/<name>_pbr.glb`.
2. Single-Mesh Polish Mode (single `<name>.glb` in `raw_3d/`, or `--input <file>`):
   - Skips high-to-low normal baking (preserving any pre-existing normal map on the mesh).
   - Bakes Cycles self-Ambient Occlusion on the mesh, applies subtle AO crevice grime,
     tunes PBR Roughness/Metallic contrast, packs ORM, and exports `exports/<name>/<name>_pbr.glb`.

Usage (headless CLI, Blender 4.2 - 5.3):
  blender --background --python scripts/bake_and_polish_pbr.py -- [options]

CLI flags (after `--`):
  --input <path>                     Single .glb file to polish (skips high-to-low normal bake)
  --high <path>                      High-poly .glb source mesh
  --base <path>                      Base/low-poly .glb target mesh
  --name <asset_name>                Asset name override (or filter when scanning raw_3d/)
  --res <int>                        Bake texture resolution in pixels (default: 2048)
  --ao-strength <float>              Subtle AO grime blend into Base Color, 0.0-1.0 (default: 0.35)
  --preset {generic,tactical-visor}  Material preset (default: generic). Automatic helmet-visor
                                     glass separation runs only when `tactical-visor` is selected
                                     (explicit "visor"/"glass" materials or vertex groups always work).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Set, Tuple

import bpy
import bmesh
from mathutils import Vector
import numpy as np


# ---------------------------------------------------------------------------
# Data Structures, Dynamic Paths & Asset Discovery
# ---------------------------------------------------------------------------


@dataclass
class AssetJob:
    name: str
    base_path: Path
    high_path: Optional[Path] = None


def resolve_project_root() -> Path:
    """Derive repository root dynamically from `Path(__file__).resolve().parent.parent`."""
    try:
        script_file = Path(__file__).resolve()
        if script_file.is_file():
            return script_file.parent.parent
    except Exception:
        pass
    return Path.cwd().resolve()


def sanitize_asset_name(raw_name: str) -> str:
    """Clean an asset stem into a safe folder/file/datablock identifier."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw_name.strip())
    cleaned = cleaned.strip(" ._")
    return cleaned or "asset"


def strip_role_suffix(stem: str) -> Tuple[str, Optional[str]]:
    """
    Split `<name>_high`, `<name>_base`, or `<name>_low` (with `_` or `-`)
    into `(clean_name, role)`. Returns `(stem, None)` if no role suffix matches.
    """
    match = re.match(r"^(.+?)[_-](high|base|low)$", stem, flags=re.IGNORECASE)
    if match:
        base_stem = match.group(1).strip(" _-")
        role = match.group(2).lower()
        if base_stem:
            return base_stem, role
    return stem, None


def resolve_input_file(path_str: str, project_root: Path) -> Path:
    """Resolve a user-supplied CLI path (supports absolute, CWD-relative, or repo-relative)."""
    raw = Path(path_str.strip().strip('"'))
    if raw.is_absolute():
        return raw.resolve()

    cwd_candidate = (Path.cwd() / raw).resolve()
    if cwd_candidate.is_file():
        return cwd_candidate

    repo_candidate = (project_root / raw).resolve()
    if repo_candidate.is_file():
        return repo_candidate

    raw_dir_candidate = (project_root / "raw_3d" / raw).resolve()
    if raw_dir_candidate.is_file():
        return raw_dir_candidate

    return repo_candidate


def find_sibling_mesh(anchor: Path, clean_name: str, suffixes: Tuple[str, ...]) -> Optional[Path]:
    """Search `anchor.parent` case-insensitively for `<clean_name><suffix>.glb`."""
    parent = anchor.parent
    if not parent.is_dir():
        return None
    wanted = {f"{clean_name}{sfx}.glb".lower(): sfx for sfx in suffixes}
    by_lower: Dict[str, Path] = {
        p.name.lower(): p
        for p in parent.iterdir()
        if p.is_file() and p.suffix.lower() == ".glb"
    }
    for sfx in suffixes:
        target_lower = f"{clean_name}{sfx}.glb".lower()
        if target_lower in by_lower and by_lower[target_lower].resolve() != anchor.resolve():
            return by_lower[target_lower].resolve()
    return None


def discover_asset_jobs(args: argparse.Namespace, project_root: Path) -> List[AssetJob]:
    """
    Build the list of `AssetJob` items from CLI flags (`--input`, `--high`, `--base`, `--name`)
    or by auto-discovering `<name>_high.glb` + `<name>_base.glb` pairs and single `<name>.glb`
    files inside `<project_root>/raw_3d/`.
    """
    # Mode 1: Explicit `--input <file>` -> Single-mesh polish (unless `--high` was also explicitly given)
    if args.input:
        base_file = resolve_input_file(args.input, project_root)
        if not base_file.is_file():
            raise FileNotFoundError(f"Input GLB file not found: {base_file}")
        high_file: Optional[Path] = None
        if args.high:
            high_file = resolve_input_file(args.high, project_root)
            if not high_file.is_file():
                raise FileNotFoundError(f"High-poly GLB file not found: {high_file}")
        inferred_name, _ = strip_role_suffix(base_file.stem)
        asset_name = sanitize_asset_name(args.name or inferred_name)
        return [AssetJob(name=asset_name, base_path=base_file, high_path=high_file)]

    # Mode 2: Explicit `--base` and/or `--high`
    if args.base or args.high:
        base_file_opt = resolve_input_file(args.base, project_root) if args.base else None
        high_file_opt = resolve_input_file(args.high, project_root) if args.high else None

        if base_file_opt is not None and not base_file_opt.is_file():
            raise FileNotFoundError(f"Base GLB file not found: {base_file_opt}")
        if high_file_opt is not None and not high_file_opt.is_file():
            raise FileNotFoundError(f"High-poly GLB file not found: {high_file_opt}")

        if base_file_opt is not None and high_file_opt is None:
            inferred_name, _ = strip_role_suffix(base_file_opt.stem)
            high_file_opt = find_sibling_mesh(
                base_file_opt, inferred_name, ("_high", "-high")
            )
            asset_name = sanitize_asset_name(args.name or inferred_name)
            return [AssetJob(name=asset_name, base_path=base_file_opt, high_path=high_file_opt)]

        if high_file_opt is not None and base_file_opt is None:
            inferred_name, _ = strip_role_suffix(high_file_opt.stem)
            sibling_base = find_sibling_mesh(
                high_file_opt, inferred_name, ("_base", "-base", "_low", "-low", "")
            )
            if sibling_base is None:
                raise FileNotFoundError(
                    f"`--high` was provided ({high_file_opt.name}), but no matching `--base` mesh was supplied or found."
                )
            asset_name = sanitize_asset_name(args.name or inferred_name)
            return [AssetJob(name=asset_name, base_path=sibling_base, high_path=high_file_opt)]

        assert base_file_opt is not None and high_file_opt is not None
        inferred_name, _ = strip_role_suffix(base_file_opt.stem)
        asset_name = sanitize_asset_name(args.name or inferred_name)
        return [AssetJob(name=asset_name, base_path=base_file_opt, high_path=high_file_opt)]

    # Mode 3: Auto-discover all `.glb` assets inside `<project_root>/raw_3d/`
    raw_dir = project_root / "raw_3d"
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Input folder not found: {raw_dir}\n"
            "Create `raw_3d/` and place `<name>_high.glb` + `<name>_base.glb` (or `<name>.glb`) inside it, "
            "or pass `--input <file.glb>`."
        )

    glb_files = [
        p.resolve()
        for p in sorted(raw_dir.iterdir(), key=lambda x: x.name.lower())
        if p.is_file() and p.suffix.lower() == ".glb"
    ]
    if not glb_files:
        raise FileNotFoundError(
            f"No `.glb` files found in {raw_dir}.\n"
            "Drop `<name>_high.glb` + `<name>_base.glb` or any single `<name>.glb` into `raw_3d/`, "
            "or pass `--input <file.glb>`."
        )

    grouped: Dict[str, Dict[str, object]] = {}
    order: List[str] = []
    for glb in glb_files:
        clean_name, role = strip_role_suffix(glb.stem)
        key = clean_name.lower()
        if key not in grouped:
            grouped[key] = {
                "display_name": clean_name,
                "high": None,
                "base": None,
                "low": None,
                "plain": None,
            }
            order.append(key)
        slot = role if role in {"high", "base", "low"} else "plain"
        if grouped[key][slot] is None:
            grouped[key][slot] = glb

    filter_key = sanitize_asset_name(args.name).lower() if args.name else None
    jobs: List[AssetJob] = []

    for key in order:
        if filter_key is not None and key != filter_key:
            continue
        entry = grouped[key]
        disp_name = sanitize_asset_name(str(entry["display_name"]))
        high_p = entry["high"] if isinstance(entry["high"], Path) else None
        base_p = entry["base"] if isinstance(entry["base"], Path) else None
        low_p = entry["low"] if isinstance(entry["low"], Path) else None
        plain_p = entry["plain"] if isinstance(entry["plain"], Path) else None

        chosen_base = base_p or low_p or plain_p
        if chosen_base is not None and high_p is not None:
            if plain_p is not None and chosen_base != plain_p:
                print(
                    f"[Discover] Using pair '{high_p.name}' + '{chosen_base.name}' "
                    f"(ignoring standalone '{plain_p.name}')."
                )
            jobs.append(AssetJob(name=disp_name, base_path=chosen_base, high_path=high_p))
        elif chosen_base is not None:
            jobs.append(AssetJob(name=disp_name, base_path=chosen_base, high_path=None))
        elif high_p is not None:
            print(
                f"[Discover] '{high_p.name}' has no matching '{disp_name}_base.glb'; "
                "running single-mesh PBR polish."
            )
            jobs.append(AssetJob(name=disp_name, base_path=high_p, high_path=None))

    if not jobs:
        raise FileNotFoundError(
            f"No matching `.glb` asset named '{args.name}' found in {raw_dir}."
        )

    return jobs


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    if argv is None:
        if "--" in sys.argv:
            argv = sys.argv[sys.argv.index("--") + 1 :]
        else:
            argv = []

    parser = argparse.ArgumentParser(
        description="Portable Blender Cycles PBR bake & Godot 4 / glTF material-polishing pipeline."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Single .glb file to polish (skips high-to-low normal baking).",
    )
    parser.add_argument(
        "--high",
        type=str,
        default=None,
        help="High-poly .glb source mesh for selected-to-active normal & AO baking.",
    )
    parser.add_argument(
        "--base",
        type=str,
        default=None,
        help="Base/low-poly .glb target mesh.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Explicit asset name override (saves outputs to exports/<name>/).",
    )
    parser.add_argument(
        "--res",
        "--resolution",
        dest="res",
        type=int,
        default=2048,
        help="Texture resolution in pixels for baked PBR maps (default: 2048).",
    )
    parser.add_argument(
        "--ao-strength",
        type=float,
        default=0.35,
        help="Subtle AO grime-multiply blend strength into Base Color, 0.0 - 1.0 (default: 0.35).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=("generic", "tactical-visor"),
        default="generic",
        help="Material tuning preset (default: generic). Automatic helmet-visor separation runs only on tactical-visor.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional custom output directory override (default: exports/<asset_name>/).",
    )
    parser.add_argument(
        "--ao-samples",
        type=int,
        default=64,
        help="Cycles ray samples for Ambient Occlusion baking (default: 64).",
    )
    parser.add_argument(
        "--cage-extrusion",
        type=float,
        default=0.0,
        help="Cycles bake cage extrusion (0.0 = auto 1.2%% of asset longest dimension).",
    )
    parser.add_argument(
        "--max-ray-distance",
        type=float,
        default=0.0,
        help="Cycles bake max ray distance (0.0 = auto 3.2%% of asset longest dimension).",
    )
    parser.add_argument(
        "--no-auto-align",
        action="store_true",
        default=False,
        help="Disable automatic AABB scale/center alignment between high and base meshes.",
    )
    parser.add_argument(
        "--visor-alpha",
        type=float,
        default=-1.0,
        help="Visor glass alpha (-1.0 = auto: 1.0 on single-shell mesh, 0.38 if inner geometry exists).",
    )
    parser.add_argument(
        "--visor-z-min",
        type=float,
        default=0.855,
        help="Normalized central-head height minimum for tactical-visor auto-detection.",
    )
    parser.add_argument(
        "--visor-z-max",
        type=float,
        default=0.948,
        help="Normalized central-head height maximum for tactical-visor auto-detection.",
    )
    parser.add_argument(
        "--save-blend",
        action="store_true",
        default=False,
        help="Also save a packed `<name>_pbr.blend` file inside exports/<name>/.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Blender 4.2 - 5.3 Safe Scene, Material, Cycles GPU & Geometry Utilities
# ---------------------------------------------------------------------------


def ensure_material_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    """
    Compatible with Blender 4.2-4.5 (where `use_nodes=True` is required to allocate `node_tree`)
    and Blender 5.0-5.3 (where `node_tree` exists by default and setting `use_nodes` is deprecated).
    """
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat.node_tree


def clear_scene() -> None:
    """Remove all scene objects and unused datablocks cleanly between batch jobs."""
    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for mat in list(bpy.data.materials):
        if mat.users == 0:
            bpy.data.materials.remove(mat)
    for ng in list(bpy.data.node_groups):
        if ng.users == 0:
            bpy.data.node_groups.remove(ng)
    for img in list(bpy.data.images):
        if img.users == 0 and img.name not in {"Render Result", "Viewer Node"}:
            bpy.data.images.remove(img)


def configure_cycles_device(scene: bpy.types.Scene, ao_samples: int) -> str:
    """Configure Cycles and enable hardware GPU acceleration when available."""
    scene.render.engine = "CYCLES"
    scene.cycles.samples = max(1, int(ao_samples))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.use_denoising = False

    prefs = bpy.context.preferences
    cycles_addon = prefs.addons.get("cycles")
    if cycles_addon is not None:
        cprefs = cycles_addon.preferences
        for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                cprefs.compute_device_type = backend
                cprefs.get_devices()
                gpu_devices = [d for d in cprefs.devices if d.type != "CPU"]
                if gpu_devices:
                    for dev in cprefs.devices:
                        dev.use = dev.type != "CPU"
                    scene.cycles.device = "GPU"
                    return f"GPU ({backend}: {gpu_devices[0].name})"
            except Exception:
                continue

    scene.cycles.device = "CPU"
    return "CPU"


def select_only(
    objects: List[bpy.types.Object], active: Optional[bpy.types.Object] = None
) -> None:
    for obj in bpy.context.view_layer.objects:
        obj.select_set(False)
    for obj in objects:
        obj.hide_viewport = False
        obj.hide_render = False
        obj.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active
    elif objects:
        bpy.context.view_layer.objects.active = objects[0]


def import_glb_as_single_mesh(filepath: Path, target_name: str) -> bpy.types.Object:
    """Import a GLB file, preserve explicit visor/glass tags, join mesh parts, and smooth normals."""
    if not filepath.is_file():
        raise FileNotFoundError(f"Required GLB mesh not found: {filepath}")

    pre_objects = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(filepath))
    imported = [obj for obj in bpy.data.objects if obj not in pre_objects]

    mesh_objs = [obj for obj in imported if obj.type == "MESH"]
    non_mesh_objs = [obj for obj in imported if obj.type != "MESH"]

    if not mesh_objs:
        raise RuntimeError(f"Imported '{filepath}' contained no MESH objects.")

    # Preserve explicit "visor" / "glass" sub-object naming via vertex group before joining
    for m_obj in mesh_objs:
        if any(k in m_obj.name.lower() for k in ("visor", "glass")):
            has_named_mat = any(
                s.material and any(k in s.material.name.lower() for k in ("visor", "glass"))
                for s in m_obj.material_slots
            )
            if not has_named_mat and len(m_obj.data.vertices) > 0:
                vg = m_obj.vertex_groups.get("visor") or m_obj.vertex_groups.new(name="visor")
                vg.add(list(range(len(m_obj.data.vertices))), 1.0, "REPLACE")

    # Unparent mesh objects while preserving world transforms so wrapper empties can be removed
    select_only(mesh_objs, active=mesh_objs[0])
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")

    for obj in non_mesh_objs:
        if obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)

    if len(mesh_objs) > 1:
        select_only(mesh_objs, active=mesh_objs[0])
        bpy.ops.object.join()
        merged = bpy.context.view_layer.objects.active
    else:
        merged = mesh_objs[0]

    merged.name = target_name
    merged.data.name = f"{target_name}_Mesh"

    select_only([merged], active=merged)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    poly_count = len(merged.data.polygons)
    if poly_count > 0:
        merged.data.polygons.foreach_set("use_smooth", [True] * poly_count)
    merged.data.update()

    return merged


def world_aabb(obj: bpy.types.Object) -> Tuple[Vector, Vector]:
    """Compute exact world-space bounding box from mesh vertices."""
    verts = obj.data.vertices
    if len(verts) == 0:
        return Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 0.0))

    coords = np.empty(len(verts) * 3, dtype=np.float32)
    verts.foreach_get("co", coords)
    coords = coords.reshape((-1, 3))

    mat = np.array(obj.matrix_world, dtype=np.float32)
    world_pts = coords @ mat[:3, :3].T + mat[:3, 3]
    mn = world_pts.min(axis=0)
    mx = world_pts.max(axis=0)
    return Vector(mn.tolist()), Vector(mx.tolist())


def max_aabb_span(obj: bpy.types.Object) -> float:
    """Return the longest world-space AABB axis (works for both standing characters and flat props)."""
    b_min, b_max = world_aabb(obj)
    size = b_max - b_min
    return max(float(size.x), float(size.y), float(size.z), 1e-4)


def align_high_to_base_if_needed(
    high_obj: bpy.types.Object, base_obj: bpy.types.Object, enable_align: bool = True
) -> None:
    """Verify high and base meshes share world space; align if normalized differently."""
    b_min, b_max = world_aabb(base_obj)
    h_min, h_max = world_aabb(high_obj)
    b_size = b_max - b_min
    h_size = h_max - h_min
    b_center = (b_min + b_max) * 0.5
    h_center = (h_min + h_max) * 0.5

    b_span = max(float(b_size.x), float(b_size.y), float(b_size.z), 1e-5)
    h_span = max(float(h_size.x), float(h_size.y), float(h_size.z), 1e-5)
    scale_ratio = b_span / h_span
    center_delta = (b_center - h_center).length / b_span

    print(
        f"[Align] Base span={b_span:.4f}, center={tuple(round(v, 4) for v in b_center)} | "
        f"High span={h_span:.4f}, center={tuple(round(v, 4) for v in h_center)}"
    )

    if enable_align and (abs(scale_ratio - 1.0) > 0.03 or center_delta > 0.025):
        print(
            f"[Align] Adjusting High mesh transform to match Base AABB "
            f"(scale_ratio={scale_ratio:.4f}, rel_offset={center_delta:.4f})..."
        )
        high_obj.scale = (scale_ratio, scale_ratio, scale_ratio)
        select_only([high_obj], active=high_obj)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        h_min2, h_max2 = world_aabb(high_obj)
        h_center2 = (h_min2 + h_max2) * 0.5
        high_obj.location += b_center - h_center2
        select_only([high_obj], active=high_obj)
        bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)


def ensure_uv_layer(base_obj: bpy.types.Object) -> str:
    """Ensure base mesh has an active UV map; auto-unwrap only if none exists."""
    mesh = base_obj.data
    if mesh.uv_layers and mesh.uv_layers.active is not None:
        return mesh.uv_layers.active.name

    print("[UV] Warning: Base mesh had no UV map; generating Smart UV Project fallback.")
    uv = mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = uv
    select_only([base_obj], active=base_obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.003)
    bpy.ops.object.mode_set(mode="OBJECT")
    return uv.name


# ---------------------------------------------------------------------------
# Color Space & Numpy Image Resampling Utilities
# ---------------------------------------------------------------------------


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0.0, 1.0)
    return np.where(
        arr <= 0.04045,
        arr / 12.92,
        np.power((arr + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0.0, 1.0)
    return np.where(
        arr <= 0.0031308,
        arr * 12.92,
        1.055 * np.power(arr, 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def resize_bilinear(img_hwc: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Pure-numpy separable bilinear resize for (H, W, C) float32 buffers."""
    src_h, src_w, channels = img_hwc.shape
    if src_h == target_h and src_w == target_w:
        return img_hwc.astype(np.float32, copy=True)

    y = (np.arange(target_h, dtype=np.float32) + 0.5) * (src_h / target_h) - 0.5
    x = (np.arange(target_w, dtype=np.float32) + 0.5) * (src_w / target_w) - 0.5
    y = np.clip(y, 0.0, max(src_h - 1, 0))
    x = np.clip(x, 0.0, max(src_w - 1, 0))

    y0 = np.floor(y).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    wy = (y - y0)[:, None, None]

    x0 = np.floor(x).astype(np.int32)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wx = (x - x0)[None, :, None]

    top = img_hwc[y0][:, x0] * (1.0 - wx) + img_hwc[y0][:, x1] * wx
    bot = img_hwc[y1][:, x0] * (1.0 - wx) + img_hwc[y1][:, x1] * wx
    out = top * (1.0 - wy) + bot * wy
    return out.reshape((target_h, target_w, channels)).astype(np.float32)


def read_blender_image_rgba(
    img: bpy.types.Image, target_res: int, as_linear_rgb: bool
) -> np.ndarray:
    """Read a Blender Image into (H, W, 4) float32; handles 8-bit sRGB vs float buffers accurately."""
    w, h = img.size[0], img.size[1]
    if w <= 0 or h <= 0:
        raise ValueError(f"Image '{img.name}' has invalid dimensions ({w}x{h}).")

    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgba = buf.reshape((h, w, 4))

    cs_name = img.colorspace_settings.name.lower()
    is_srgb_encoded = (not img.is_float) and ("srgb" in cs_name)

    if as_linear_rgb and is_srgb_encoded:
        rgba[..., :3] = srgb_to_linear(rgba[..., :3])

    if h != target_res or w != target_res:
        rgba = resize_bilinear(rgba, target_res, target_res)
    return rgba


def save_array_as_png(
    name: str,
    rgba_hwc: np.ndarray,
    filepath: Path,
    colorspace: str = "Non-Color",
) -> bpy.types.Image:
    """Write an (H, W, 4) float32 buffer [0..1] to disk as PNG and return the Blender Image."""
    h, w, c = rgba_hwc.shape
    assert c == 4, "Expected RGBA 4-channel array."
    filepath.parent.mkdir(parents=True, exist_ok=True)

    existing = bpy.data.images.get(name)
    if existing is not None:
        bpy.data.images.remove(existing)

    img = bpy.data.images.new(
        name=name, width=w, height=h, alpha=True, float_buffer=False
    )
    img.colorspace_settings.name = colorspace
    flat = np.clip(rgba_hwc, 0.0, 1.0).astype(np.float32).ravel()
    img.pixels.foreach_set(flat)
    img.filepath_raw = str(filepath)
    img.file_format = "PNG"
    img.save()
    return img


def box_blur_2d(channel_hw: np.ndarray, radius: int = 2) -> np.ndarray:
    """Fast 2D separable box blur in pure numpy for local micro-contrast detection."""
    if radius <= 0:
        return channel_hw
    k = 2 * radius + 1
    padded_x = np.pad(channel_hw, ((0, 0), (radius, radius)), mode="edge")
    csum_x = np.cumsum(
        np.pad(padded_x, ((0, 0), (1, 0)), mode="constant"), axis=1, dtype=np.float64
    )
    blur_x = ((csum_x[:, k:] - csum_x[:, :-k]) / k).astype(np.float32)

    padded_y = np.pad(blur_x, ((radius, radius), (0, 0)), mode="edge")
    csum_y = np.cumsum(
        np.pad(padded_y, ((1, 0), (0, 0)), mode="constant"), axis=0, dtype=np.float64
    )
    blur_xy = ((csum_y[k:, :] - csum_y[:-k, :]) / k).astype(np.float32)
    return blur_xy


def rgb_to_hsv_np(rgb_srgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..1] -> H [0..360), S [0..1], V [0..1]."""
    r = rgb_srgb[..., 0]
    g = rgb_srgb[..., 1]
    b = rgb_srgb[..., 2]

    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc

    v = maxc
    s = np.where(maxc > 1e-6, delta / np.maximum(maxc, 1e-6), 0.0)

    h = np.zeros_like(maxc)
    mask = delta > 1e-6
    r_max = mask & (maxc == r)
    g_max = mask & (maxc == g)
    b_max = mask & (maxc == b)

    h[r_max] = (60.0 * ((g[r_max] - b[r_max]) / delta[r_max])) % 360.0
    h[g_max] = 60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0)
    h[b_max] = 60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0)
    return h.astype(np.float32), s.astype(np.float32), v.astype(np.float32)


# ---------------------------------------------------------------------------
# Extract Source Base Color / Roughness / Metallic / Normal from Input GLB
# ---------------------------------------------------------------------------


def trace_upstream_image(
    socket: Optional[bpy.types.NodeSocket], visited: Optional[Set[bpy.types.Node]] = None
) -> Tuple[Optional[bpy.types.Image], Optional[int]]:
    """
    Walk upstream from a shader socket to find a feeding ShaderNodeTexImage.
    Returns (Image, channel_index_if_separated_else_None).
    """
    if visited is None:
        visited = set()
    if socket is None or not socket.is_linked:
        return None, None

    link = socket.links[0]
    from_node = link.from_node
    from_sock = link.from_socket
    if from_node in visited:
        return None, None
    visited.add(from_node)

    if from_node.type == "TEX_IMAGE" and from_node.image is not None:
        return from_node.image, None

    if from_node.type in {"SEPXYZ", "SEPRGB", "SEPARATE_COLOR"}:
        ch_map = {
            "R": 0,
            "Red": 0,
            "X": 0,
            "G": 1,
            "Green": 1,
            "Y": 1,
            "B": 2,
            "Blue": 2,
            "Z": 2,
        }
        ch_idx = ch_map.get(from_sock.name)
        for inp in from_node.inputs:
            img, _ = trace_upstream_image(inp, visited)
            if img is not None:
                return img, ch_idx

    for inp in from_node.inputs:
        img, ch = trace_upstream_image(inp, visited)
        if img is not None:
            return img, ch
    return None, None


def bake_vertex_colors_fallback(
    base_obj: bpy.types.Object, resolution: int
) -> np.ndarray:
    """If the input GLB used vertex colors instead of an image texture, bake them to linear RGBA."""
    mesh = base_obj.data
    color_attr_name = None
    if hasattr(mesh, "color_attributes") and len(mesh.color_attributes) > 0:
        color_attr_name = mesh.color_attributes[0].name

    if color_attr_name is None:
        # Check scalar Base Color factor on Principled BSDF before falling back to mid-gray
        base_factor = (0.5, 0.5, 0.5, 1.0)
        for mat in mesh.materials:
            if mat and mat.node_tree:
                bsdf = next(
                    (n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"),
                    None,
                )
                if bsdf and "Base Color" in bsdf.inputs:
                    val = bsdf.inputs["Base Color"].default_value
                    base_factor = (float(val[0]), float(val[1]), float(val[2]), float(val[3]))
                    break
        print("[Albedo] No Base Color texture or vertex color attribute found; using material Base Color factor.")
        return np.full((resolution, resolution, 4), base_factor, dtype=np.float32)

    print(
        f"[Albedo] Baking vertex color attribute '{color_attr_name}' to {resolution}x{resolution} map..."
    )
    temp_mat = bpy.data.materials.new(name="__Temp_VCol_Bake")
    nt = ensure_material_node_tree(temp_mat)
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    emit_node = nt.nodes.new("ShaderNodeEmission")
    attr_node = nt.nodes.new("ShaderNodeAttribute")
    attr_node.attribute_name = color_attr_name
    nt.links.new(attr_node.outputs["Color"], emit_node.inputs["Color"])
    nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

    bake_img = bpy.data.images.new(
        "__vcol_bake", width=resolution, height=resolution, alpha=True, float_buffer=True
    )
    bake_img.colorspace_settings.name = "Non-Color"
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = bake_img
    nt.nodes.active = tex_node
    tex_node.select = True

    margin_px = max(8, resolution // 128)
    orig_mats = list(base_obj.data.materials)
    base_obj.data.materials.clear()
    base_obj.data.materials.append(temp_mat)

    select_only([base_obj], active=base_obj)
    bpy.ops.object.bake(
        type="EMIT",
        use_selected_to_active=False,
        margin=margin_px,
        margin_type="EXTEND",
        use_clear=True,
    )

    rgba_lin = read_blender_image_rgba(bake_img, resolution, as_linear_rgb=False)

    base_obj.data.materials.clear()
    for m in orig_mats:
        base_obj.data.materials.append(m)
    bpy.data.images.remove(bake_img)
    bpy.data.materials.remove(temp_mat)
    return rgba_lin


def extract_source_maps(
    base_obj: bpy.types.Object, resolution: int
) -> Tuple[
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """
    Extract `(base_color_linear_rgba, input_roughness_hw, input_metallic_hw, input_normal_rgba)`
    from the imported base mesh before rebuilding PBR materials.
    """
    albedo_lin: Optional[np.ndarray] = None
    in_rough: Optional[np.ndarray] = None
    in_metal: Optional[np.ndarray] = None
    in_normal: Optional[np.ndarray] = None

    for mat in base_obj.data.materials:
        if mat is None or mat.node_tree is None:
            continue
        bsdf = next(
            (n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None
        )
        if bsdf is None:
            continue

        if albedo_lin is None:
            b_img, _ = trace_upstream_image(bsdf.inputs.get("Base Color"))
            if b_img is not None:
                print(
                    f"[Input] Found Base Color texture '{b_img.name}' "
                    f"({b_img.size[0]}x{b_img.size[1]})."
                )
                albedo_lin = read_blender_image_rgba(
                    b_img, resolution, as_linear_rgb=True
                )

        if in_rough is None:
            r_img, r_ch = trace_upstream_image(bsdf.inputs.get("Roughness"))
            if r_img is not None:
                r_rgba = read_blender_image_rgba(
                    r_img, resolution, as_linear_rgb=False
                )
                ch = 1 if r_ch is None else r_ch  # glTF standard puts Roughness in G (1)
                in_rough = r_rgba[..., ch].copy()
                print(
                    f"[Input] Found Roughness channel (ch={ch}) from '{r_img.name}'."
                )

        if in_metal is None:
            m_img, m_ch = trace_upstream_image(bsdf.inputs.get("Metallic"))
            if m_img is not None:
                m_rgba = read_blender_image_rgba(
                    m_img, resolution, as_linear_rgb=False
                )
                ch = 2 if m_ch is None else m_ch  # glTF standard puts Metallic in B (2)
                in_metal = m_rgba[..., ch].copy()
                print(
                    f"[Input] Found Metallic channel (ch={ch}) from '{m_img.name}'."
                )

        if in_normal is None:
            n_img, _ = trace_upstream_image(bsdf.inputs.get("Normal"))
            if n_img is not None:
                print(
                    f"[Input] Found existing Normal texture '{n_img.name}' "
                    f"({n_img.size[0]}x{n_img.size[1]})."
                )
                in_normal = read_blender_image_rgba(
                    n_img, resolution, as_linear_rgb=False
                )

    if albedo_lin is None:
        albedo_lin = bake_vertex_colors_fallback(base_obj, resolution)

    return albedo_lin, in_rough, in_metal, in_normal


# ---------------------------------------------------------------------------
# Cycles Baking (High-to-Base Normal + AO, or Single-Mesh Self-AO)
# ---------------------------------------------------------------------------


def prepare_temp_bake_target_nodes(
    base_obj: bpy.types.Object, target_img: bpy.types.Image
) -> List[Tuple[bpy.types.NodeTree, bpy.types.Node]]:
    """Attach & select a temporary active Image Texture node on every material slot of `base_obj`."""
    if len(base_obj.data.materials) == 0:
        default_mat = bpy.data.materials.new(name="__Bake_Temp_Slot")
        ensure_material_node_tree(default_mat)
        base_obj.data.materials.append(default_mat)

    for idx, slot in enumerate(base_obj.material_slots):
        if slot.material is None:
            fallback_mat = bpy.data.materials.new(name=f"__Bake_Temp_Slot_{idx}")
            ensure_material_node_tree(fallback_mat)
            slot.material = fallback_mat

    created: List[Tuple[bpy.types.NodeTree, bpy.types.Node]] = []
    seen_mats: Set[bpy.types.Material] = set()
    for slot in base_obj.material_slots:
        mat = slot.material
        if mat in seen_mats:
            continue
        seen_mats.add(mat)
        nt = ensure_material_node_tree(mat)
        for n in nt.nodes:
            n.select = False
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.name = "__Cycles_Bake_Target"
        tex_node.image = target_img
        tex_node.select = True
        nt.nodes.active = tex_node
        created.append((nt, tex_node))
    return created


def cleanup_temp_bake_target_nodes(
    created: List[Tuple[bpy.types.NodeTree, bpy.types.Node]]
) -> None:
    for nt, node in created:
        if node.name in nt.nodes:
            nt.nodes.remove(node)


def bake_normal_and_ao_maps(
    asset_name: str,
    high_obj: Optional[bpy.types.Object],
    base_obj: bpy.types.Object,
    existing_normal_rgba: Optional[np.ndarray],
    output_dir: Path,
    resolution: int,
    cage_extrusion: float,
    max_ray_distance: float,
) -> Tuple[Optional[bpy.types.Image], np.ndarray]:
    """
    - When `high_obj` is provided: bakes OpenGL (+X/+Y/+Z) Tangent-Space Normal and Cycles AO
      from `high_obj` onto `base_obj` (`use_selected_to_active=True`).
    - When `high_obj` is `None` (single-mesh mode): skips high-to-low normal baking (preserving
      `existing_normal_rgba` if the input `.glb` already carried a normal map) and bakes Cycles
      self-Ambient Occlusion directly on `base_obj` (`use_selected_to_active=False`).
    """
    asset_span = max_aabb_span(base_obj)
    eff_extrusion = cage_extrusion if cage_extrusion > 0.0 else (asset_span * 0.012)
    eff_max_ray = max_ray_distance if max_ray_distance > 0.0 else (asset_span * 0.032)
    ao_distance = asset_span * 0.20

    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("BakeWorld")
    scene.world.light_settings.ao_factor = 1.0
    scene.world.light_settings.distance = ao_distance

    margin_px = max(8, resolution // 128)
    output_dir.mkdir(parents=True, exist_ok=True)

    normal_img: Optional[bpy.types.Image] = None

    # 1. Tangent-Space Normal Map (High -> Base only)
    if high_obj is not None:
        print(
            f"[Bake] High-to-Low Cycles bake @ {resolution}x{resolution} | "
            f"cage_extrusion={eff_extrusion:.5f}, max_ray_distance={eff_max_ray:.5f}, "
            f"ao_distance={ao_distance:.4f}, margin={margin_px}px"
        )
        nrm_img_name = f"{asset_name}_normal"
        existing_img = bpy.data.images.get(nrm_img_name)
        if existing_img is not None:
            bpy.data.images.remove(existing_img)

        normal_img = bpy.data.images.new(
            name=nrm_img_name,
            width=resolution,
            height=resolution,
            alpha=False,
            float_buffer=False,
        )
        normal_img.colorspace_settings.name = "Non-Color"

        temp_nodes = prepare_temp_bake_target_nodes(base_obj, normal_img)
        try:
            select_only([high_obj, base_obj], active=base_obj)
            bpy.ops.object.bake(
                type="NORMAL",
                normal_space="TANGENT",
                normal_r="POS_X",
                normal_g="POS_Y",
                normal_b="POS_Z",
                use_selected_to_active=True,
                use_cage=False,
                cage_extrusion=eff_extrusion,
                max_ray_distance=eff_max_ray,
                margin=margin_px,
                margin_type="EXTEND",
                use_clear=True,
            )
        finally:
            cleanup_temp_bake_target_nodes(temp_nodes)

        nrm_path = output_dir / f"{asset_name}_normal.png"
        normal_img.filepath_raw = str(nrm_path)
        normal_img.file_format = "PNG"
        normal_img.save()
        print(f"[Bake] Saved tangent-space Normal map -> {nrm_path}")
    else:
        print(
            f"[Bake] Single-mesh mode @ {resolution}x{resolution}: skipping high-to-low normal bake."
        )
        if existing_normal_rgba is not None:
            nrm_path = output_dir / f"{asset_name}_normal.png"
            normal_img = save_array_as_png(
                f"{asset_name}_normal",
                existing_normal_rgba,
                nrm_path,
                colorspace="Non-Color",
            )
            print(f"[Bake] Preserved existing input Normal map -> {nrm_path}")

    # 2. Cycles Ambient Occlusion Map (Selected-to-Active if `high_obj`, else Self-AO on `base_obj`)
    ao_bake_img = bpy.data.images.new(
        name=f"__{asset_name}_ao_raw",
        width=resolution,
        height=resolution,
        alpha=False,
        float_buffer=True,
    )
    ao_bake_img.colorspace_settings.name = "Non-Color"

    temp_nodes = prepare_temp_bake_target_nodes(base_obj, ao_bake_img)
    try:
        if high_obj is not None:
            select_only([high_obj, base_obj], active=base_obj)
            bpy.ops.object.bake(
                type="AO",
                use_selected_to_active=True,
                use_cage=False,
                cage_extrusion=eff_extrusion,
                max_ray_distance=eff_max_ray,
                margin=margin_px,
                margin_type="EXTEND",
                use_clear=True,
            )
        else:
            select_only([base_obj], active=base_obj)
            bpy.ops.object.bake(
                type="AO",
                use_selected_to_active=False,
                margin=margin_px,
                margin_type="EXTEND",
                use_clear=True,
            )
    finally:
        cleanup_temp_bake_target_nodes(temp_nodes)

    ao_rgba = read_blender_image_rgba(ao_bake_img, resolution, as_linear_rgb=False)
    ao_hw = np.clip(ao_rgba[..., 0], 0.0, 1.0)
    bpy.data.images.remove(ao_bake_img)

    ao_out_rgba = np.stack([ao_hw, ao_hw, ao_hw, np.ones_like(ao_hw)], axis=-1)
    ao_path = output_dir / f"{asset_name}_ao.png"
    save_array_as_png(
        f"{asset_name}_ao", ao_out_rgba, ao_path, colorspace="Non-Color"
    )
    print(
        f"[Bake] Saved Ambient Occlusion map -> {ao_path} "
        f"(P10={np.percentile(ao_hw, 10):.3f}, Median={np.median(ao_hw):.3f}, P90={np.percentile(ao_hw, 90):.3f})"
    )

    return normal_img, ao_hw


# ---------------------------------------------------------------------------
# AO Grime Albedo Multiply, PBR Roughness Contrast & ORM Packing
# ---------------------------------------------------------------------------


def synthesize_aged_albedo_and_pbr_maps(
    asset_name: str,
    preset: str,
    albedo_lin_rgba: np.ndarray,
    ao_hw: np.ndarray,
    in_rough_hw: Optional[np.ndarray],
    in_metal_hw: Optional[np.ndarray],
    ao_strength: float,
    output_dir: Path,
) -> Tuple[bpy.types.Image, bpy.types.Image, np.ndarray]:
    """
    1. Subtly multiplies Cycles AO into Base Color in linear RGB with a warm umbra crevice tint.
    2. Tunes PBR Roughness & Metallic contrast for real-time engines (Godot 4 / glTF 2.0):
       - Preserves and sharpens input TRELLIS Roughness & Metallic channels across arbitrary props
         (including colored metals like gold/brass/copper, wood, stone, leather, polymers, cloth).
       - Expands mushy AI mid-range roughness so matte fabrics/surfaces sit at ~0.82-0.95 and
         smooth armor/ceramics/metals catch crisp highlights at ~0.24-0.50, with AO crevice dust.
    3. Packs a single glTF 2.0 ORM texture (`R=Occlusion`, `G=Roughness`, `B=Metallic`).
    """
    base_lin = np.clip(albedo_lin_rgba[..., :3], 0.0, 1.0)
    alpha = np.clip(albedo_lin_rgba[..., 3:4], 0.0, 1.0)

    # --- Step A: Subtle warm-grime AO multiply into Base Color (linear light) ---
    eff_ao_strength = float(np.clip(ao_strength, 0.0, 1.0))
    ao_curved = np.power(np.clip(ao_hw, 0.0, 1.0), 1.15)
    crevice_weight = ((1.0 - ao_curved) * eff_ao_strength)[..., None]

    grime_tint_lin = np.array([0.13, 0.12, 0.10], dtype=np.float32).reshape((1, 1, 3))
    grime_shaded = base_lin * grime_tint_lin
    aged_lin = base_lin * (1.0 - crevice_weight) + grime_shaded * crevice_weight
    aged_srgb = linear_to_srgb(aged_lin)

    albedo_out_rgba = np.concatenate([aged_srgb, alpha], axis=-1)
    albedo_path = output_dir / f"{asset_name}_albedo.png"
    albedo_img = save_array_as_png(
        f"{asset_name}_albedo", albedo_out_rgba, albedo_path, colorspace="sRGB"
    )
    print(
        f"[PBR] Saved AO-enriched Base Color map (ao_strength={eff_ao_strength:.2f}) -> {albedo_path}"
    )

    # --- Step B: PBR Roughness & Metallic Contrast Tuning ---
    orig_srgb = linear_to_srgb(base_lin)
    hue, sat, val = rgb_to_hsv_np(orig_srgb)

    lum_lin = (
        0.2126 * base_lin[..., 0]
        + 0.7152 * base_lin[..., 1]
        + 0.0722 * base_lin[..., 2]
    )
    lum_blur = box_blur_2d(lum_lin, radius=3)
    high_freq_edge = np.clip(np.abs(lum_lin - lum_blur) * 6.0, 0.0, 1.0)
    exposed_ridge = np.clip((ao_hw - 0.68) / 0.25, 0.0, 1.0)
    deep_dust_mask = np.clip((0.38 - ao_hw) / 0.28, 0.0, 1.0)

    if preset == "tactical-visor":
        # Specialized tactical fabric (0.85-0.95) vs ballistic armor/steel (0.28-0.50) curve
        is_earth_or_olive = (hue >= 18.0) & (hue <= 155.0)
        fabric_chroma = np.where(
            is_earth_or_olive, np.clip((sat - 0.11) / 0.16, 0.0, 1.0), 0.0
        )
        desat_score = np.clip((0.15 - sat) / 0.12, 0.0, 1.0)
        bright_glint = np.clip((val - 0.38) / 0.30, 0.0, 1.0)
        steel_heur = desat_score * exposed_ridge * np.maximum(
            bright_glint, high_freq_edge * 0.85
        )
        if in_metal_hw is not None:
            steel_mask = np.clip(
                0.55 * np.clip((in_metal_hw - 0.20) / 0.55, 0.0, 1.0)
                + 0.65 * steel_heur,
                0.0,
                1.0,
            )
        else:
            steel_mask = np.clip(steel_heur * 1.35, 0.0, 1.0)

        armor_desat = np.clip((0.20 - sat) / 0.14, 0.0, 1.0)
        armor_val = np.clip((val - 0.14) / 0.16, 0.0, 1.0) * np.clip(
            (0.75 - val) / 0.25, 0.25, 1.0
        )
        armor_exp = np.clip((ao_hw - 0.52) / 0.30, 0.0, 1.0)
        plate_heur = (
            armor_desat * armor_val * armor_exp * (1.0 - 0.75 * fabric_chroma)
        )
        if in_rough_hw is not None:
            r_med = float(np.median(in_rough_hw))
            trellis_smooth = np.clip((r_med - in_rough_hw + 0.08) / 0.28, 0.0, 1.0)
            plate_mask = np.clip(
                0.55 * trellis_smooth * (1.0 - 0.65 * fabric_chroma)
                + 0.60 * plate_heur,
                0.0,
                1.0,
            )
        else:
            plate_mask = np.clip(plate_heur * 1.25, 0.0, 1.0)

        cordura_micro = (
            0.55 * (1.0 - ao_hw)
            + 0.25 * (1.0 - np.clip(val, 0.0, 1.0))
            + 0.20 * high_freq_edge
        )
        rough_matte = np.clip(0.85 + 0.10 * np.clip(cordura_micro, 0.0, 1.0), 0.85, 0.95)
        rough_hard = np.clip(
            0.35
            + 0.15
            * np.clip(
                0.65 * (1.0 - high_freq_edge) + 0.35 * (1.0 - exposed_ridge), 0.0, 1.0
            ),
            0.35,
            0.50,
        )
        rough_metal = np.clip(0.28 + 0.08 * (1.0 - bright_glint), 0.28, 0.36)

        plate_blend = np.clip((plate_mask - 0.30) / 0.32, 0.0, 1.0)
        plate_blend = plate_blend * plate_blend * (3.0 - 2.0 * plate_blend)
        steel_blend = np.clip((steel_mask - 0.28) / 0.30, 0.0, 1.0)
        steel_blend = steel_blend * steel_blend * (3.0 - 2.0 * steel_blend)

        roughness = rough_matte * (1.0 - plate_blend) + rough_hard * plate_blend
        roughness = roughness * (1.0 - steel_blend) + rough_metal * steel_blend
        roughness = (
            roughness * (1.0 - 0.70 * deep_dust_mask) + 0.92 * (0.70 * deep_dust_mask)
        )
        roughness = np.clip(roughness, 0.28, 0.95).astype(np.float32)

        metallic = (0.10 * plate_blend * (1.0 - deep_dust_mask)) + (0.82 * steel_blend)
        metallic = np.clip(metallic, 0.0, 0.92).astype(np.float32)
    else:
        # Generic preset for arbitrary characters & props (preserves colored metals, wood, stone, cloth, polymers)
        if in_metal_hw is not None:
            # Clean noise floor (<0.12 -> 0.0) while preserving gold/brass/steel/painted metals
            m_norm = np.clip((in_metal_hw - 0.12) / 0.72, 0.0, 1.0)
            metallic = (m_norm * m_norm * (3.0 - 2.0 * m_norm) * 0.95).astype(np.float32)
        else:
            desat_glint = (
                np.clip((0.14 - sat) / 0.11, 0.0, 1.0)
                * exposed_ridge
                * np.clip((val - 0.45) / 0.32, 0.0, 1.0)
            )
            m_norm = np.clip((desat_glint - 0.30) / 0.40, 0.0, 1.0)
            metallic = (m_norm * m_norm * (3.0 - 2.0 * m_norm) * 0.88).astype(np.float32)

        if in_rough_hw is not None:
            # Expand compressed mid-gray AI roughness via centered S-curve around 0.52
            r_centered = np.clip((in_rough_hw - 0.18) / 0.68, 0.0, 1.0)
            r_scurve = r_centered * r_centered * (3.0 - 2.0 * r_centered)
            roughness = 0.24 + 0.70 * r_scurve
            # Subtle micro-detail & metallic polish refinement
            roughness = roughness - 0.05 * high_freq_edge * (1.0 - r_scurve)
            roughness = np.where(
                metallic > 0.5, np.minimum(roughness, 0.44), roughness
            )
        else:
            # Albedo + AO fallback estimator when input GLB carries no roughness map
            hard_glint = (
                np.clip((0.20 - sat) / 0.15, 0.0, 1.0)
                * np.clip((ao_hw - 0.55) / 0.30, 0.0, 1.0)
                * np.clip((val - 0.22) / 0.35, 0.0, 1.0)
            )
            h_blend = np.clip((hard_glint - 0.25) / 0.40, 0.0, 1.0)
            h_blend = h_blend * h_blend * (3.0 - 2.0 * h_blend)
            matte_base = 0.82 + 0.11 * (
                0.6 * (1.0 - ao_hw) + 0.4 * high_freq_edge
            )
            smooth_base = 0.32 + 0.16 * (1.0 - exposed_ridge)
            roughness = matte_base * (1.0 - h_blend) + smooth_base * h_blend
            roughness = roughness * (1.0 - metallic) + 0.30 * metallic

        # Recessed AO crevices accumulate matte dust across all asset types
        roughness = (
            roughness * (1.0 - 0.55 * deep_dust_mask) + 0.91 * (0.55 * deep_dust_mask)
        )
        roughness = np.clip(roughness, 0.22, 0.95).astype(np.float32)
        metallic = (metallic * (1.0 - 0.50 * deep_dust_mask)).astype(np.float32)

    print(
        f"[PBR] Roughness stats ({preset}): P10={np.percentile(roughness, 10):.3f}, "
        f"Median={np.median(roughness):.3f}, P90={np.percentile(roughness, 90):.3f} | "
        f"Metallic P90={np.percentile(metallic, 90):.3f}"
    )

    ones = np.ones_like(roughness)
    save_array_as_png(
        f"{asset_name}_roughness",
        np.stack([roughness, roughness, roughness, ones], axis=-1),
        output_dir / f"{asset_name}_roughness.png",
        colorspace="Non-Color",
    )
    save_array_as_png(
        f"{asset_name}_metallic",
        np.stack([metallic, metallic, metallic, ones], axis=-1),
        output_dir / f"{asset_name}_metallic.png",
        colorspace="Non-Color",
    )

    orm_rgba = np.stack([ao_hw, roughness, metallic, ones], axis=-1)
    orm_path = output_dir / f"{asset_name}_orm.png"
    orm_img = save_array_as_png(
        f"{asset_name}_orm", orm_rgba, orm_path, colorspace="Non-Color"
    )
    print(f"[PBR] Saved packed ORM texture (R=AO, G=Rough, B=Metal) -> {orm_path}")

    return albedo_img, orm_img, aged_srgb


# ---------------------------------------------------------------------------
# Visor / Glass Material Separation (Explicit Slot/Group, or `tactical-visor`)
# ---------------------------------------------------------------------------


def detect_visor_polygons(
    base_obj: bpy.types.Object,
    allow_auto_helmet_heuristic: bool,
    z_min_norm: float,
    z_max_norm: float,
) -> Tuple[List[int], bool]:
    """
    1. Always checks for explicit material slots or vertex groups named 'visor' or 'glass'.
    2. Only runs automatic 3D head-front helmet-visor detection when `allow_auto_helmet_heuristic`
       is True (`--preset tactical-visor`).
    Returns `(visor_poly_indices, has_inner_face_geometry)`.
    """
    mesh = base_obj.data
    if len(mesh.polygons) == 0:
        return [], False

    # Tier 1: Explicit material slot or vertex group named 'visor' or 'glass' (always honored)
    for slot_idx, slot in enumerate(base_obj.material_slots):
        if slot.material and any(
            k in slot.material.name.lower() for k in ("visor", "glass")
        ):
            explicit = [p.index for p in mesh.polygons if p.material_index == slot_idx]
            if explicit:
                print(
                    f"[Visor] Using {len(explicit)} polygons from explicit material slot '{slot.material.name}'."
                )
                return explicit, _check_inner_surface_behind_visor(base_obj, explicit)

    for vg in base_obj.vertex_groups:
        if any(k in vg.name.lower() for k in ("visor", "glass")):
            vg_idx = vg.index
            v_in_group: Set[int] = set()
            for v in mesh.vertices:
                for g in v.groups:
                    if g.group == vg_idx and g.weight > 0.5:
                        v_in_group.add(v.index)
            explicit = [
                p.index
                for p in mesh.polygons
                if sum(1 for vi in p.vertices if vi in v_in_group)
                >= len(p.vertices) // 2 + 1
            ]
            if explicit:
                print(
                    f"[Visor] Using {len(explicit)} polygons from explicit vertex group '{vg.name}'."
                )
                return explicit, _check_inner_surface_behind_visor(base_obj, explicit)

    if not allow_auto_helmet_heuristic:
        return [], False

    # Tier 2: Automatic 3D head-front spatial + normal + flood-fill classifier (`--preset tactical-visor`)
    verts = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts)
    verts = verts.reshape((-1, 3))

    min_xyz = verts.min(axis=0)
    max_xyz = verts.max(axis=0)
    span_x = max(float(max_xyz[0] - min_xyz[0]), 1e-4)
    center_x = float((min_xyz[0] + max_xyz[0]) * 0.5)
    foot_z = float(min_xyz[2])

    # Measure top of helmet inside central X column so shoulder antennas do not skew height
    central_column = np.abs(verts[:, 0] - center_x) < (0.10 * span_x)
    if np.any(central_column):
        helmet_top_z = float(np.percentile(verts[central_column, 2], 99.7))
    else:
        helmet_top_z = float(max_xyz[2])

    body_height = max(helmet_top_z - foot_z, 1e-4)

    head_band = (
        (verts[:, 2] >= foot_z + 0.83 * body_height)
        & (verts[:, 2] <= foot_z + 0.99 * body_height)
        & (np.abs(verts[:, 0] - center_x) < 0.18 * span_x)
    )
    if not np.any(head_band):
        print("[Visor] Warning: Could not isolate head-band vertices for tactical-visor heuristic.")
        return [], False

    head_pts = verts[head_band]
    head_min = head_pts.min(axis=0)
    head_max = head_pts.max(axis=0)
    head_center_x = float((head_min[0] + head_max[0]) * 0.5)
    head_center_y = float((head_min[1] + head_max[1]) * 0.5)
    head_width = max(float(head_max[0] - head_min[0]), 1e-4)

    foot_band = verts[:, 2] <= (foot_z + 0.06 * body_height)
    if np.any(foot_band):
        foot_mid_y = float(np.median(verts[foot_band, 1]))
        calf_band = (verts[:, 2] > foot_z + 0.12 * body_height) & (
            verts[:, 2] < foot_z + 0.22 * body_height
        )
        calf_mid_y = float(np.median(verts[calf_band, 1])) if np.any(calf_band) else 0.0
        forward_sign_y = -1.0 if (foot_mid_y <= calf_mid_y) else 1.0
    else:
        forward_sign_y = -1.0

    z_lo = foot_z + z_min_norm * body_height
    z_hi = foot_z + z_max_norm * body_height
    max_half_x = 0.43 * head_width

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()

    candidates: Set[int] = set()
    seed_face_idx: Optional[int] = None
    best_seed_score = -1e9

    visor_mid_z = 0.5 * (z_lo + z_hi)
    for f in bm.faces:
        c = f.calc_center_median()
        if not (z_lo <= c.z <= z_hi):
            continue
        if abs(c.x - head_center_x) > max_half_x:
            continue
        fwd_pos = (c.y - head_center_y) * forward_sign_y
        if fwd_pos < 0.02 * head_width:
            continue

        n = f.normal
        fwd_n = n.y * forward_sign_y
        if fwd_n < 0.34 or abs(n.z) > 0.52:
            continue

        candidates.add(f.index)
        score = (
            fwd_pos * 2.0
            - abs(c.x - head_center_x) * 1.5
            - abs(c.z - visor_mid_z) * 2.0
        )
        if score > best_seed_score:
            best_seed_score = score
            seed_face_idx = f.index

    if seed_face_idx is None or not candidates:
        bm.free()
        print(
            "[Visor] Automatic tactical-visor classifier matched 0 faces "
            "(adjust --visor-z-min / --visor-z-max if needed)."
        )
        return [], False

    visited_comp: Set[int] = {seed_face_idx}
    queue: deque[int] = deque([seed_face_idx])
    while queue:
        curr = queue.popleft()
        face = bm.faces[curr]
        for edge in face.edges:
            for lf in edge.link_faces:
                if lf.index in candidates and lf.index not in visited_comp:
                    visited_comp.add(lf.index)
                    queue.append(lf.index)

    filled = set(visited_comp)
    for f in bm.faces:
        if f.index in filled:
            continue
        neighbor_faces = {
            lf.index for e in f.edges for lf in e.link_faces if lf.index != f.index
        }
        if neighbor_faces and sum(
            1 for ni in neighbor_faces if ni in visited_comp
        ) >= max(2, len(neighbor_faces) - 1):
            filled.add(f.index)

    bm.free()
    selected_indices = sorted(filled)
    has_inner = _check_inner_surface_behind_visor(base_obj, selected_indices)
    print(
        f"[Visor] Automatically isolated {len(selected_indices)} contiguous visor polygons "
        f"(inner_face_mesh_detected={has_inner})."
    )
    return selected_indices, has_inner


def _check_inner_surface_behind_visor(
    base_obj: bpy.types.Object, poly_indices: List[int]
) -> bool:
    """Raycast inward behind visor polygons to detect whether a separate inner head surface exists."""
    mesh = base_obj.data
    if not poly_indices:
        return False

    span = max_aabb_span(base_obj)
    eps = span * 0.002
    max_inner_gap = span * 0.048

    visor_set = set(poly_indices)
    sample_step = max(1, len(poly_indices) // 32)
    hits_inner = 0
    tested = 0

    for idx in poly_indices[::sample_step]:
        poly = mesh.polygons[idx]
        n_len = poly.normal.length
        if n_len < 1e-6:
            continue
        inward_dir = -poly.normal.normalized()
        origin = poly.center + inward_dir * eps
        hit, _loc, _norm, face_idx = base_obj.ray_cast(
            origin, inward_dir, distance=max_inner_gap
        )
        tested += 1
        if hit and face_idx not in visor_set:
            hits_inner += 1

    return tested > 0 and (hits_inner / tested) >= 0.35


def build_scratched_visor_textures(
    asset_name: str,
    aged_albedo_srgb: np.ndarray,
    ao_hw: np.ndarray,
    output_dir: Path,
    res: int = 1024,
) -> Tuple[bpy.types.Image, bpy.types.Image]:
    """
    Generate dedicated visor Base Color (cool polycarbonate tint) and Visor ORM
    with micro-scratch glass roughness locked strictly to [0.08, 0.15].
    """
    albedo_vis = resize_bilinear(aged_albedo_srgb, res, res)
    ao_vis = resize_bilinear(ao_hw[..., None], res, res)[..., 0]

    vis_lin = srgb_to_linear(albedo_vis) * np.array(
        [0.88, 0.94, 0.97], dtype=np.float32
    )
    vis_srgb = linear_to_srgb(vis_lin)
    vis_albedo_rgba = np.concatenate(
        [vis_srgb, np.ones((res, res, 1), dtype=np.float32)], axis=-1
    )
    vis_albedo_img = save_array_as_png(
        f"{asset_name}_visor_albedo",
        vis_albedo_rgba,
        output_dir / f"{asset_name}_visor_albedo.png",
        colorspace="sRGB",
    )

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        indexing="ij",
    )
    rng = np.random.default_rng(seed=4202)
    scratch_accum = np.zeros((res, res), dtype=np.float32)
    for _ in range(36):
        angle = float(rng.uniform(-0.45, 0.45))
        freq = float(rng.uniform(90.0, 260.0))
        phase = float(rng.uniform(0.0, 6.283))
        coord = xx * math.cos(angle) + yy * math.sin(angle)
        streak = np.sin(coord * freq + phase)
        thin_line = np.clip((streak - 0.965) / 0.035, 0.0, 1.0)
        envelope = np.clip(
            np.sin((xx * rng.uniform(3.0, 8.0) + yy * rng.uniform(3.0, 8.0)) + phase),
            0.0,
            1.0,
        )
        scratch_accum = np.maximum(scratch_accum, thin_line * (envelope ** 2))

    lum = (
        0.299 * vis_srgb[..., 0]
        + 0.587 * vis_srgb[..., 1]
        + 0.114 * vis_srgb[..., 2]
    )
    albedo_scuff = np.clip(np.abs(lum - box_blur_2d(lum, radius=2)) * 8.0, 0.0, 1.0)

    visor_rough = (
        0.088
        + 0.042 * scratch_accum
        + 0.014 * albedo_scuff
        + 0.006 * (1.0 - np.clip(ao_vis, 0.0, 1.0))
    )
    visor_rough = np.clip(visor_rough, 0.08, 0.15).astype(np.float32)

    print(
        f"[Visor] Visor glass roughness verified: min={visor_rough.min():.3f}, "
        f"median={np.median(visor_rough):.3f}, max={visor_rough.max():.3f} (target 0.08-0.15)"
    )

    ones = np.ones_like(visor_rough)
    zeros = np.zeros_like(visor_rough)
    save_array_as_png(
        f"{asset_name}_visor_roughness",
        np.stack([visor_rough, visor_rough, visor_rough, ones], axis=-1),
        output_dir / f"{asset_name}_visor_roughness.png",
        colorspace="Non-Color",
    )

    vis_orm_rgba = np.stack(
        [np.clip(ao_vis, 0.0, 1.0), visor_rough, zeros, ones], axis=-1
    )
    vis_orm_img = save_array_as_png(
        f"{asset_name}_visor_orm",
        vis_orm_rgba,
        output_dir / f"{asset_name}_visor_orm.png",
        colorspace="Non-Color",
    )
    return vis_albedo_img, vis_orm_img


# ---------------------------------------------------------------------------
# Blender 4.2 - 5.3 Compatible glTF 2.0 Shader Graph & Export
# ---------------------------------------------------------------------------


def get_or_create_gltf_material_output_group() -> bpy.types.NodeTree:
    """
    Create or retrieve Blender's official `glTF Material Output` node group across
    Blender 4.2 (`gltf2_blender_material_helpers`), Blender 4.3-5.3 (`material_helpers`),
    or fallback `NodeTreeInterface` creation.
    """
    group_name = "glTF Material Output"
    helper_mod = None
    for mod_path in (
        "io_scene_gltf2.blender.com.material_helpers",
        "io_scene_gltf2.blender.com.gltf2_blender_material_helpers",
    ):
        try:
            helper_mod = __import__(
                mod_path, fromlist=["create_settings_group", "get_gltf_node_name"]
            )
            break
        except ImportError:
            continue

    if helper_mod is not None:
        try:
            group_name = helper_mod.get_gltf_node_name()
            if group_name in bpy.data.node_groups:
                return bpy.data.node_groups[group_name]
            return helper_mod.create_settings_group(group_name)
        except Exception:
            pass

    if group_name in bpy.data.node_groups:
        return bpy.data.node_groups[group_name]

    ng = bpy.data.node_groups.new(group_name, "ShaderNodeTree")
    ng.interface.new_socket(
        "Occlusion", in_out="INPUT", socket_type="NodeSocketFloat"
    )
    ng.nodes.new("NodeGroupOutput")
    ng.nodes.new("NodeGroupInput")
    return ng


def set_bsdf_input_safe(
    bsdf: bpy.types.Node, names: Tuple[str, ...], value: float | Tuple[float, ...]
) -> None:
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return


def build_godot_gltf_material(
    name: str,
    albedo_img: Optional[bpy.types.Image],
    orm_img: bpy.types.Image,
    normal_img: Optional[bpy.types.Image],
    is_visor_glass: bool = False,
    visor_transparent: bool = False,
    visor_alpha: float = 0.38,
) -> bpy.types.Material:
    """
    Construct a glTF-2.0 compliant PBR shader tree (compatible with Blender 4.2 - 5.3)
    packing `R=Occlusion`, `G=Roughness`, `B=Metallic` into a single ORM texture.
    """
    existing = bpy.data.materials.get(name)
    if existing is not None:
        bpy.data.materials.remove(existing)

    mat = bpy.data.materials.new(name=name)
    nt = ensure_material_node_tree(mat)
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (520, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    if is_visor_glass and visor_transparent:
        set_bsdf_input_safe(bsdf, ("Base Color",), (0.14, 0.18, 0.20, 1.0))
        set_bsdf_input_safe(bsdf, ("Alpha",), float(np.clip(visor_alpha, 0.15, 0.85)))
        set_bsdf_input_safe(bsdf, ("Transmission Weight", "Transmission"), 0.78)
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    else:
        if albedo_img is not None:
            alb_node = nt.nodes.new("ShaderNodeTexImage")
            alb_node.label = "Base Color (AO Enriched)"
            alb_node.image = albedo_img
            alb_node.location = (-520, 260)
            nt.links.new(alb_node.outputs["Color"], bsdf.inputs["Base Color"])
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        if hasattr(mat, "blend_method"):
            mat.blend_method = "OPAQUE"

    if is_visor_glass:
        set_bsdf_input_safe(bsdf, ("IOR",), 1.56)
        set_bsdf_input_safe(bsdf, ("Specular IOR Level", "Specular"), 0.70)
        set_bsdf_input_safe(bsdf, ("Coat Weight", "Clearcoat"), 0.88)
        set_bsdf_input_safe(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.08)

    # Packed ORM Texture -> Separate Color -> R: glTF Occlusion, G: Roughness, B: Metallic
    orm_node = nt.nodes.new("ShaderNodeTexImage")
    orm_node.label = "ORM (R=AO, G=Rough, B=Metal)"
    orm_node.image = orm_img
    orm_node.location = (-520, -40)

    sep_node = nt.nodes.new("ShaderNodeSeparateColor")
    sep_node.mode = "RGB"
    sep_node.location = (-220, -40)
    nt.links.new(orm_node.outputs["Color"], sep_node.inputs["Color"])

    nt.links.new(sep_node.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep_node.outputs["Blue"], bsdf.inputs["Metallic"])

    gltf_group = get_or_create_gltf_material_output_group()
    gltf_out = nt.nodes.new("ShaderNodeGroup")
    gltf_out.node_tree = gltf_group
    gltf_out.label = "glTF Material Output"
    gltf_out.location = (180, -320)
    if "Occlusion" in gltf_out.inputs:
        nt.links.new(sep_node.outputs["Red"], gltf_out.inputs["Occlusion"])

    # Optional Tangent-Space Normal Map (present on high-to-low bakes or pre-existing normal textures)
    if normal_img is not None:
        nrm_tex = nt.nodes.new("ShaderNodeTexImage")
        nrm_tex.label = "Tangent Normal"
        nrm_tex.image = normal_img
        nrm_tex.location = (-520, -340)

        nrm_map = nt.nodes.new("ShaderNodeNormalMap")
        nrm_map.space = "TANGENT"
        nrm_map.inputs["Strength"].default_value = 0.45 if is_visor_glass else 1.0
        nrm_map.location = (-220, -340)
        nt.links.new(nrm_tex.outputs["Color"], nrm_map.inputs["Color"])
        nt.links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def assign_materials_to_base(
    base_obj: bpy.types.Object,
    body_mat: bpy.types.Material,
    visor_mat: Optional[bpy.types.Material],
    visor_poly_indices: List[int],
) -> None:
    """Assign primary PBR material (slot 0) and optional visor glass material (slot 1 if active)."""
    mesh = base_obj.data
    mesh.materials.clear()
    mesh.materials.append(body_mat)

    poly_count = len(mesh.polygons)
    if visor_mat is not None and len(visor_poly_indices) > 0:
        mesh.materials.append(visor_mat)
        mat_indices = [0] * poly_count
        for pidx in visor_poly_indices:
            if 0 <= pidx < poly_count:
                mat_indices[pidx] = 1
        mesh.polygons.foreach_set("material_index", mat_indices)
        mesh.update()
        print(
            f"[Material] Assigned Slot 0 ('{body_mat.name}') to {poly_count - len(visor_poly_indices)} faces "
            f"and Slot 1 ('{visor_mat.name}') to {len(visor_poly_indices)} visor faces."
        )
    else:
        if poly_count > 0:
            mesh.polygons.foreach_set("material_index", [0] * poly_count)
        mesh.update()
        print(
            f"[Material] Assigned single material '{body_mat.name}' to all {poly_count} faces."
        )


def export_godot_glb(
    base_obj: bpy.types.Object, filepath: Path, has_normal_map: bool
) -> None:
    """Export `base_obj` as an engine-ready binary glTF (.glb), filtering props dynamically for Blender 4.2-5.3."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    select_only([base_obj], active=base_obj)

    export_kwargs: Dict[str, object] = {
        "filepath": str(filepath),
        "export_format": "GLB",
        "use_selection": True,
        "export_yup": True,
        "export_apply": True,
        "export_texcoords": True,
        "export_normals": True,
        "export_tangents": bool(has_normal_map),
        "export_materials": "EXPORT",
        "export_image_format": "AUTO",
    }

    supported_props = {
        p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties
    }
    safe_kwargs = {k: v for k, v in export_kwargs.items() if k in supported_props}

    bpy.ops.export_scene.gltf(**safe_kwargs)
    print(f"[Export] Exported engine-ready GLB -> {filepath}")


# ---------------------------------------------------------------------------
# Per-Asset & Batch Pipeline Execution
# ---------------------------------------------------------------------------


def process_single_job(
    job: AssetJob, args: argparse.Namespace, project_root: Path
) -> Path:
    """Execute the full bake/polish/ORM/export workflow for one `AssetJob`."""
    if args.output_dir:
        base_out = Path(args.output_dir)
        if not base_out.is_absolute():
            base_out = (project_root / base_out).resolve()
        output_dir = base_out / job.name if args.input is None and args.base is None else base_out
    else:
        output_dir = (project_root / "exports" / job.name).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    mode_str = "High-to-Low Bake" if job.high_path is not None else "Single-Mesh Polish"
    print("-" * 76)
    print(
        f"[Asset: {job.name}] Mode: {mode_str} | Preset: {args.preset} | Res: {args.res}px"
    )
    print(f"  Base : {job.base_path}")
    if job.high_path is not None:
        print(f"  High : {job.high_path}")
    print(f"  Out  : {output_dir}")
    print("-" * 76)

    clear_scene()
    device_desc = configure_cycles_device(bpy.context.scene, args.ao_samples)
    print(f"[Cycles] Compute backend: {device_desc}")

    high_obj: Optional[bpy.types.Object] = None
    if job.high_path is not None:
        print(f"[Import] Loading high-poly mesh: {job.high_path}")
        high_obj = import_glb_as_single_mesh(job.high_path, f"{job.name}_High")
        print(
            f"[Import] High-poly stats: {len(high_obj.data.vertices):,} verts, "
            f"{len(high_obj.data.polygons):,} faces"
        )

    print(f"[Import] Loading base mesh: {job.base_path}")
    base_obj = import_glb_as_single_mesh(job.base_path, f"{job.name}_Base")
    uv_name = ensure_uv_layer(base_obj)
    print(
        f"[Import] Base mesh stats: {len(base_obj.data.vertices):,} verts, "
        f"{len(base_obj.data.polygons):,} faces (UV='{uv_name}')"
    )

    if high_obj is not None:
        align_high_to_base_if_needed(
            high_obj, base_obj, enable_align=(not args.no_auto_align)
        )

    albedo_lin_rgba, in_rough_hw, in_metal_hw, in_normal_rgba = extract_source_maps(
        base_obj, args.res
    )

    # 1. Cycles Normal (high->base only) & Ambient Occlusion (high->base or self-AO)
    normal_img, ao_hw = bake_normal_and_ao_maps(
        asset_name=job.name,
        high_obj=high_obj,
        base_obj=base_obj,
        existing_normal_rgba=in_normal_rgba,
        output_dir=output_dir,
        resolution=args.res,
        cage_extrusion=args.cage_extrusion,
        max_ray_distance=args.max_ray_distance,
    )

    if high_obj is not None and high_obj.name in bpy.data.objects:
        bpy.data.objects.remove(high_obj, do_unlink=True)
        high_obj = None

    # 2. AO Grime Multiply into Base Color + Roughness/Metallic Tuning + ORM Packing
    albedo_aged_img, body_orm_img, aged_srgb = synthesize_aged_albedo_and_pbr_maps(
        asset_name=job.name,
        preset=args.preset,
        albedo_lin_rgba=albedo_lin_rgba,
        ao_hw=ao_hw,
        in_rough_hw=in_rough_hw,
        in_metal_hw=in_metal_hw,
        ao_strength=args.ao_strength,
        output_dir=output_dir,
    )

    # 3. Optional Visor Glass Separation (explicit 'visor'/'glass' slot/group, or `--preset tactical-visor`)
    allow_auto_visor = args.preset == "tactical-visor"
    visor_polys, has_inner_face = detect_visor_polygons(
        base_obj,
        allow_auto_helmet_heuristic=allow_auto_visor,
        z_min_norm=args.visor_z_min,
        z_max_norm=args.visor_z_max,
    )

    body_mat = build_godot_gltf_material(
        name=f"{job.name}_PBR",
        albedo_img=albedo_aged_img,
        orm_img=body_orm_img,
        normal_img=normal_img,
        is_visor_glass=False,
    )

    visor_mat: Optional[bpy.types.Material] = None
    if len(visor_polys) > 0:
        visor_albedo_img, visor_orm_img = build_scratched_visor_textures(
            asset_name=job.name,
            aged_albedo_srgb=aged_srgb,
            ao_hw=ao_hw,
            output_dir=output_dir,
            res=min(args.res, 1024),
        )
        if args.visor_alpha >= 0.0:
            use_transparent_visor = args.visor_alpha < 0.999
            eff_visor_alpha = args.visor_alpha
        else:
            use_transparent_visor = has_inner_face
            eff_visor_alpha = 0.38 if has_inner_face else 1.0

        visor_mat = build_godot_gltf_material(
            name=f"{job.name}_Visor_Glass",
            albedo_img=visor_albedo_img,
            orm_img=visor_orm_img,
            normal_img=normal_img,
            is_visor_glass=True,
            visor_transparent=use_transparent_visor,
            visor_alpha=eff_visor_alpha,
        )

    assign_materials_to_base(base_obj, body_mat, visor_mat, visor_polys)

    # 4. Export Engine-Ready GLB (and optional packed .blend) into `exports/<asset_name>/`
    out_glb_path = output_dir / f"{job.name}_pbr.glb"
    export_godot_glb(
        base_obj, out_glb_path, has_normal_map=(normal_img is not None)
    )

    if args.save_blend:
        blend_path = output_dir / f"{job.name}_pbr.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), pack_all=True)
        print(f"[Save] Saved packed Blender scene -> {blend_path}")

    return out_glb_path


def run_pipeline(args: Optional[argparse.Namespace] = None) -> None:
    if args is None:
        args = parse_args()

    project_root = resolve_project_root()
    print("=" * 76)
    print(f"[TRELLIS.2 PBR Pipeline] Repository Root: {project_root}")
    print(f"[TRELLIS.2 PBR Pipeline] Blender {bpy.app.version_string}")
    print("=" * 76)

    jobs = discover_asset_jobs(args, project_root)
    print(f"[Discover] Queued {len(jobs)} asset(s) for PBR processing.")

    completed: List[Path] = []
    failures: List[Tuple[str, Exception]] = []

    for job in jobs:
        try:
            out_glb = process_single_job(job, args, project_root)
            completed.append(out_glb)
        except Exception as exc:
            if len(jobs) == 1:
                raise
            print(f"[Error] Failed processing asset '{job.name}': {exc}")
            failures.append((job.name, exc))

    print("=" * 76)
    print(
        f"[TRELLIS.2 PBR Pipeline] Finished {len(completed)}/{len(jobs)} asset(s)."
    )
    for out_p in completed:
        print(f"  -> {out_p}")
    if failures:
        for failed_name, err in failures:
            print(f"  [FAILED] {failed_name}: {err}")
        sys.exit(1)
    print("=" * 76)


if __name__ == "__main__":
    run_pipeline()
