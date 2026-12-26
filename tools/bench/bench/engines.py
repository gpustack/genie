"""Clone/update latest upstream engine sources and build them into BENCH_HOME/engines/."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess

from .config import BenchConfig, ENGINE_REPOS


@dataclass(frozen=True)
class BuiltEngine:
    """Resolved executable and provenance for one benchmarked engine."""

    name: str
    executable: Path
    source_dir: Path
    git_sha: str
    version_text: str


def _run(cmd: list[str], cwd: Path | None = None, dry_run: bool = False) -> None:
    where = f" (cwd={cwd})" if cwd else ""
    print(f"[engines] $ {' '.join(cmd)}{where}")
    if dry_run:
        return
    subprocess.run(cmd, cwd=cwd, check=True)


def _git_head(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sync_git_repo(name: str, url: str, dest: Path, update: bool, pin: str | None, dry_run: bool) -> None:
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        clone_cmd = ["git", "clone"]
        if not pin:
            clone_cmd.extend(["--depth", "1"])
        clone_cmd.extend([url, str(dest)])
        _run(clone_cmd, dry_run=dry_run)
    elif update and not pin:
        _run(["git", "-C", str(dest), "pull", "--ff-only"], dry_run=dry_run)

    if pin:
        _run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", pin], dry_run=dry_run)
        _run(["git", "-C", str(dest), "checkout", "--detach", pin], dry_run=dry_run)


def _probe_version(cmd: list[str], dry_run: bool) -> str:
    if dry_run:
        return "dry-run"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        text = (proc.stdout or proc.stderr).strip()
        return text.splitlines()[0] if text else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_genie(config: BenchConfig) -> BuiltEngine:
    if "genie" in config.engine_bins:
        exe = config.engine_bins["genie"].expanduser().resolve()
        return BuiltEngine("genie", exe, config.paths.repo_root, _git_head(config.paths.repo_root), _probe_version([str(exe), "--version"], config.dry_run))

    exe = config.paths.repo_root / "target" / "release" / "genie"
    if not config.skip_build or not exe.is_file():
        _run(["cargo", "build", "--release", "--locked", "-p", "genie"], cwd=config.paths.repo_root, dry_run=config.dry_run)
    return BuiltEngine(
        name="genie",
        executable=exe,
        source_dir=config.paths.repo_root,
        git_sha=_git_head(config.paths.repo_root),
        version_text=_probe_version([str(exe), "--version"], config.dry_run),
    )


def build_dllmcpp(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("dllm.cpp")
    explicit_bin = config.engine_bins.get("dllm.cpp")
    env_bin = os.environ.get("DLLM_CPP_BIN")
    if explicit_bin is not None or env_bin:
        raw_bin = explicit_bin if explicit_bin is not None else Path(str(env_bin))
        exe = raw_bin.expanduser().resolve()
        if not config.dry_run and not exe.is_file():
            raise RuntimeError(
                f"dllm.cpp server binary not found at {exe}; build llama-server from DiffuSpace/dllm.cpp "
                "or pass --engine-bin dllm.cpp=/path/to/llama-server or set DLLM_CPP_BIN."
            )
        src_dir = exe.parent.parent.parent if exe.parent.name == "bin" and exe.parent.parent.name == "build" else dest
        return BuiltEngine(
            "dllm.cpp",
            exe,
            src_dir,
            _git_head(src_dir),
            _probe_version([str(exe), "--version"], config.dry_run),
        )

    build_dir = dest / "build"
    exe = build_dir / "bin" / "llama-server"
    if config.skip_build and not config.dry_run and not exe.is_file():
        raise RuntimeError(
            f"dllm.cpp server binary not found at {exe} with --skip-build; "
            "omit --skip-build to build DiffuSpace/dllm.cpp, or pass --engine-bin dllm.cpp=/path/to/llama-server / DLLM_CPP_BIN."
        )

    _sync_git_repo(
        "dllm.cpp",
        ENGINE_REPOS["dllm.cpp"].repo_url,
        dest,
        config.update_engines,
        config.engine_pins.get("dllm.cpp"),
        config.dry_run,
    )
    if not config.skip_build or not exe.is_file():
        jobs = str(os.cpu_count() or 8)
        _run(
            [
                "cmake",
                "-S",
                str(dest),
                "-B",
                str(build_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DLLAMA_BUILD_UI=OFF",
            ],
            cwd=dest,
            dry_run=config.dry_run,
        )
        _run(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                "Release",
                "--target",
                "llama-server",
                "-j",
                jobs,
            ],
            cwd=dest,
            dry_run=config.dry_run,
        )
    return BuiltEngine(
        name="dllm.cpp",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version([str(exe), "--version"], config.dry_run),
    )


def build_llamacpp(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("llama.cpp")
    if "llama.cpp" in config.engine_bins:
        exe = config.engine_bins["llama.cpp"].expanduser().resolve()
        return BuiltEngine("llama.cpp", exe, dest, _git_head(dest), _probe_version([str(exe), "--version"], config.dry_run))

    _sync_git_repo("llama.cpp", ENGINE_REPOS["llama.cpp"].repo_url, dest, config.update_engines, config.engine_pins.get("llama.cpp"), config.dry_run)
    build_dir = dest / "build"
    exe = build_dir / "bin" / "llama-server"
    if not config.skip_build or not exe.is_file():
        jobs = str(os.cpu_count() or 8)
        _run(
            ["cmake", "-B", str(build_dir), "-DGGML_METAL=ON", "-DCMAKE_BUILD_TYPE=Release"],
            cwd=dest,
            dry_run=config.dry_run,
        )
        _run(
            ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", jobs],
            cwd=dest,
            dry_run=config.dry_run,
        )
    return BuiltEngine(
        name="llama.cpp",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version([str(exe), "--version"], config.dry_run),
    )


def build_mlxlm(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("mlx-lm")
    if "mlx-lm" in config.engine_bins:
        exe = config.engine_bins["mlx-lm"].expanduser().resolve()
        return BuiltEngine("mlx-lm", exe, dest, _git_head(dest), _probe_version([str(exe), "--help"], config.dry_run))

    _sync_git_repo("mlx-lm", ENGINE_REPOS["mlx-lm"].repo_url, dest, config.update_engines, config.engine_pins.get("mlx-lm"), config.dry_run)
    venv = dest / ".venv"
    exe = venv / "bin" / "mlx_lm.server"
    py = venv / "bin" / "python"
    if not config.skip_build or not exe.is_file():
        if shutil.which("uv"):
            if not venv.exists():
                _run(["uv", "venv", str(venv), "--python", "3.11"], dry_run=config.dry_run)
            _run(["uv", "pip", "install", "--python", str(py), "-e", str(dest)], dry_run=config.dry_run)
        else:
            if not venv.exists():
                _run(["python3", "-m", "venv", str(venv)], dry_run=config.dry_run)
            _run([str(py), "-m", "pip", "install", "--upgrade", "-e", str(dest)], dry_run=config.dry_run)
    return BuiltEngine(
        name="mlx-lm",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version([str(py), "-c", "import mlx_lm; print(mlx_lm.__version__)"], config.dry_run),
    )


def build_mlxdspark(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("mlx-dspark")
    if "mlx-dspark" in config.engine_bins:
        exe = config.engine_bins["mlx-dspark"].expanduser().resolve()
        return BuiltEngine("mlx-dspark", exe, dest, _git_head(dest), _probe_version([str(exe), "--help"], config.dry_run))

    _sync_git_repo(
        "mlx-dspark",
        ENGINE_REPOS["mlx-dspark"].repo_url,
        dest,
        config.update_engines,
        config.engine_pins.get("mlx-dspark"),
        config.dry_run,
    )
    venv = dest / ".venv"
    exe = venv / "bin" / "mlx-dspark"
    py = venv / "bin" / "python"
    if not config.skip_build or not exe.is_file():
        if shutil.which("uv"):
            if not venv.exists():
                _run(["uv", "venv", str(venv), "--python", "3.11"], dry_run=config.dry_run)
            _run(["uv", "pip", "install", "--python", str(py), "-e", str(dest)], dry_run=config.dry_run)
        else:
            if not venv.exists():
                _run(["python3", "-m", "venv", str(venv)], dry_run=config.dry_run)
            _run([str(py), "-m", "pip", "install", "--upgrade", "-e", str(dest)], dry_run=config.dry_run)
    return BuiltEngine(
        name="mlx-dspark",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version(
            [str(py), "-c", "import importlib.metadata as m; print(m.version('mlx-dspark'))"],
            config.dry_run,
        ),
    )


def build_uzu(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("uzu")
    if "uzu" in config.engine_bins:
        exe = config.engine_bins["uzu"].expanduser().resolve()
        return BuiltEngine("uzu", exe, dest, _git_head(dest), _probe_version([str(exe), "--version"], config.dry_run))

    _sync_git_repo("uzu", ENGINE_REPOS["uzu"].repo_url, dest, config.update_engines, config.engine_pins.get("uzu"), config.dry_run)
    exe = dest / "target" / "release" / "cli"
    if not config.skip_build or not exe.is_file():
        _run(["cargo", "build", "--release", "-p", "cli"], cwd=dest, dry_run=config.dry_run)
    if not config.dry_run and not exe.is_file():
        # Newer uzu layouts may name the binary uzu_cli or uzu.
        for candidate in ("uzu_cli", "uzu", "cli"):
            cand = dest / "target" / "release" / candidate
            if cand.is_file():
                exe = cand
                break
    return BuiltEngine(
        name="uzu",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version([str(exe), "--version"], config.dry_run),
    )


def build_splash(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("splash")
    if "splash" in config.engine_bins:
        exe = config.engine_bins["splash"].expanduser().resolve()
        return BuiltEngine("splash", exe, dest, _git_head(dest), _probe_version([str(exe), "--version"], config.dry_run))

    _sync_git_repo("splash", ENGINE_REPOS["splash"].repo_url, dest, config.update_engines, config.engine_pins.get("splash"), config.dry_run)
    exe = dest / "splash"
    if not config.skip_build or not (dest / "build" / "splash").is_file():
        jobs = str(os.cpu_count() or 8)
        _run(["make", f"-j{jobs}", "all", "install-environment"], cwd=dest, dry_run=config.dry_run)
    return BuiltEngine(
        name="splash",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version([str(exe), "--version"], config.dry_run),
    )


def build_strata(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("strata")
    if "strata" in config.engine_bins:
        exe = config.engine_bins["strata"].expanduser().resolve()
        return BuiltEngine("strata", exe, dest, _git_head(dest), _probe_version([str(exe), "--version"], config.dry_run))

    _sync_git_repo(
        "strata",
        ENGINE_REPOS["strata"].repo_url,
        dest,
        config.update_engines,
        config.engine_pins.get("strata"),
        config.dry_run,
    )
    build_dir = dest / "build-inkling"
    exe = build_dir / "strata-inkling"
    if not config.skip_build or not exe.is_file():
        jobs = str(os.cpu_count() or 8)
        cmake_cmd = [
            "cmake",
            "-S",
            str(dest / "engine" / "src" / "inkling2"),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        if shutil.which("ninja"):
            cmake_cmd.extend(["-G", "Ninja"])
        _run(cmake_cmd, cwd=dest, dry_run=config.dry_run)
        _run(
            ["cmake", "--build", str(build_dir), "--target", "strata-inkling", "-j", jobs],
            cwd=dest,
            dry_run=config.dry_run,
        )

    venv = dest / ".venv"
    py = venv / "bin" / "python"
    reqs = dest / "terminal" / "requirements.txt"
    if (not config.skip_build or not py.is_file()) and (config.dry_run or reqs.is_file()):
        if shutil.which("uv"):
            if not venv.exists():
                _run(["uv", "venv", str(venv), "--python", "3.11"], dry_run=config.dry_run)
            _run(["uv", "pip", "install", "--python", str(py), "-r", str(reqs)], dry_run=config.dry_run)
        else:
            if not venv.exists():
                _run(["python3", "-m", "venv", str(venv)], dry_run=config.dry_run)
            _run([str(py), "-m", "pip", "install", "-r", str(reqs)], dry_run=config.dry_run)

    return BuiltEngine(
        name="strata",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version([str(exe), "--version"], config.dry_run),
    )


def build_omlx(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("omlx")
    if "omlx" in config.engine_bins:
        exe = config.engine_bins["omlx"].expanduser().resolve()
        py = exe.parent / "python"
        ver = (
            _probe_version(
                [str(py), "-c", "import importlib.metadata as m; print(m.version('omlx'))"],
                config.dry_run,
            )
            if py.is_file()
            else _probe_version([str(exe), "--version"], config.dry_run)
        )
        return BuiltEngine("omlx", exe, dest, _git_head(dest), ver)

    _sync_git_repo(
        "omlx",
        ENGINE_REPOS["omlx"].repo_url,
        dest,
        config.update_engines,
        config.engine_pins.get("omlx"),
        config.dry_run,
    )
    venv = dest / ".venv"
    exe = venv / "bin" / "omlx"
    py = venv / "bin" / "python"
    if not config.skip_build or not exe.is_file():
        if shutil.which("uv"):
            if not venv.exists():
                _run(["uv", "venv", str(venv), "--python", "3.12"], dry_run=config.dry_run)
            _run(["uv", "pip", "install", "--python", str(py), "-e", str(dest)], dry_run=config.dry_run)
            _run(
                ["uv", "pip", "install", "--python", str(py), "setuptools>=68", "cmake>=3.25", "nanobind>=2.0"],
                dry_run=config.dry_run,
            )
        else:
            if not venv.exists():
                _run(["python3", "-m", "venv", str(venv)], dry_run=config.dry_run)
            _run([str(py), "-m", "pip", "install", "--upgrade", "-e", str(dest)], dry_run=config.dry_run)
            _run(
                [str(py), "-m", "pip", "install", "--quiet", "setuptools>=68", "cmake>=3.25", "nanobind>=2.0"],
                dry_run=config.dry_run,
            )
        # Compile oMLX's native Metal custom kernels (same as `make kernels`) so oMLX
        # runs at full native performance instead of generic fallbacks.
        if not config.dry_run:
            kernel_env = {**os.environ, "OMLX_WITH_CUSTOM_KERNEL": "1"}
            print(f"[engines] $ OMLX_WITH_CUSTOM_KERNEL=1 {py} setup.py build_ext --inplace (cwd={dest})")
            proc = subprocess.run(
                [str(py), "setup.py", "build_ext", "--inplace"],
                cwd=dest,
                env=kernel_env,
                check=False,
            )
            if proc.returncode != 0:
                print(
                    "[engines] warning: oMLX custom Metal kernel build exited non-zero; "
                    "continuing with standard MLX kernels"
                )
        else:
            print(f"[engines] $ OMLX_WITH_CUSTOM_KERNEL=1 {py} setup.py build_ext --inplace (cwd={dest})")

    return BuiltEngine(
        name="omlx",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version(
            [str(py), "-c", "import importlib.metadata as m; print(m.version('omlx'))"],
            config.dry_run,
        ),
    )


def build_mlxvlm(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("mlx-vlm")
    if "mlx-vlm" in config.engine_bins:
        exe = config.engine_bins["mlx-vlm"].expanduser().resolve()
        py = exe.parent / "python"
        ver = (
            _probe_version([str(py), "-c", "import importlib.metadata as m; print(m.version('mlx-vlm'))"], config.dry_run)
            if py.is_file()
            else _probe_version([str(exe), "--help"], config.dry_run)
        )
        return BuiltEngine("mlx-vlm", exe, dest, _git_head(dest), ver)

    _sync_git_repo("mlx-vlm", ENGINE_REPOS["mlx-vlm"].repo_url, dest, config.update_engines, config.engine_pins.get("mlx-vlm"), config.dry_run)
    venv = dest / ".venv"
    exe = venv / "bin" / "mlx_vlm.server"
    py = venv / "bin" / "python"
    if not config.skip_build or not exe.is_file():
        if shutil.which("uv"):
            if not venv.exists():
                _run(["uv", "venv", str(venv), "--python", "3.12"], dry_run=config.dry_run)
            _run(["uv", "pip", "install", "--python", str(py), "-e", str(dest)], dry_run=config.dry_run)
        else:
            if not venv.exists():
                _run(["python3", "-m", "venv", str(venv)], dry_run=config.dry_run)
            _run([str(py), "-m", "pip", "install", "--upgrade", "-e", str(dest)], dry_run=config.dry_run)
    return BuiltEngine(
        name="mlx-vlm",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version([str(py), "-c", "import importlib.metadata as m; print(m.version('mlx-vlm'))"], config.dry_run),
    )


def build_kapitsa(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("kapitsa")
    if "kapitsa" in config.engine_bins:
        exe = config.engine_bins["kapitsa"].expanduser().resolve()
        src = exe.parent.parent if exe.parent.name == "build" else dest
        return BuiltEngine("kapitsa", exe, src, _git_head(src), _probe_version([str(exe), "--version"], config.dry_run))

    _sync_git_repo(
        "kapitsa",
        ENGINE_REPOS["kapitsa"].repo_url,
        dest,
        config.update_engines,
        config.engine_pins.get("kapitsa"),
        config.dry_run,
    )
    build_dir = dest / "build"
    exe = build_dir / "kapitsa"
    if not config.skip_build or not exe.is_file():
        jobs = str(os.cpu_count() or 8)
        _run(
            ["cmake", "-S", str(dest), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
            cwd=dest,
            dry_run=config.dry_run,
        )
        _run(
            ["cmake", "--build", str(build_dir), "--target", "kapitsa", "-j", jobs],
            cwd=dest,
            dry_run=config.dry_run,
        )
    return BuiltEngine(
        name="kapitsa",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version([str(exe), "--version"], config.dry_run),
    )


def build_inferrax(config: BenchConfig) -> BuiltEngine:
    dest = config.paths.engine_dir("inferrax")
    explicit_bin = config.engine_bins.get("inferrax")
    env_bin = os.environ.get("INFERRAX_BIN")
    if explicit_bin is not None or env_bin:
        raw_bin = explicit_bin if explicit_bin is not None else Path(str(env_bin))
        exe = raw_bin.expanduser().resolve()
        if not config.dry_run and not exe.is_file():
            raise RuntimeError(
                f"inferrax binary not found at {exe}; pass --engine-bin inferrax=/path/to/inferrax "
                "or set INFERRAX_BIN."
            )
        src_dir = (
            exe.parent.parent.parent
            if exe.parent.name in ("release", "debug") and exe.parent.parent.name == "target"
            else dest
        )
        return BuiltEngine(
            "inferrax",
            exe,
            src_dir,
            _git_head(src_dir),
            _probe_version([str(exe), "--version"], config.dry_run),
        )

    which_bin = shutil.which("inferrax")
    if which_bin:
        exe = Path(which_bin).expanduser().resolve()
        src_dir = (
            exe.parent.parent.parent
            if exe.parent.name in ("release", "debug") and exe.parent.parent.name == "target"
            else dest
        )
        return BuiltEngine(
            "inferrax",
            exe,
            src_dir,
            _git_head(src_dir),
            _probe_version([str(exe), "--version"], config.dry_run),
        )

    exe = dest / "target" / "release" / "inferrax"
    if config.skip_build and not config.dry_run and not exe.is_file():
        raise RuntimeError(
            f"inferrax binary not found at {exe} with --skip-build; "
            "omit --skip-build, add `inferrax` to PATH, or pass --engine-bin inferrax=/path/to/inferrax / INFERRAX_BIN."
        )

    _sync_git_repo(
        "inferrax",
        ENGINE_REPOS["inferrax"].repo_url,
        dest,
        config.update_engines,
        config.engine_pins.get("inferrax"),
        config.dry_run,
    )
    if not config.skip_build or not exe.is_file():
        _run(["cargo", "build", "--release", "--locked"], cwd=dest, dry_run=config.dry_run)
    return BuiltEngine(
        name="inferrax",
        executable=exe,
        source_dir=dest,
        git_sha=_git_head(dest),
        version_text=_probe_version([str(exe), "--version"], config.dry_run),
    )


BUILDERS = {
    "genie": build_genie,
    "dllm.cpp": build_dllmcpp,
    "llama.cpp": build_llamacpp,
    "mlx-lm": build_mlxlm,
    "mlx-vlm": build_mlxvlm,
    "mlx-dspark": build_mlxdspark,
    "uzu": build_uzu,
    "splash": build_splash,
    "strata": build_strata,
    "omlx": build_omlx,
    "kapitsa": build_kapitsa,
    "inferrax": build_inferrax,
}


def prepare_engines(config: BenchConfig) -> dict[str, BuiltEngine]:
    """Update and build every requested engine supported by at least one selected model."""

    built: dict[str, BuiltEngine] = {}
    for name in config.engines:
        if (
            config.models
            and name not in config.model_overrides
            and all(m.unsupported_engine_reason(name) is not None for m in config.models)
        ):
            dest = config.paths.engine_dir(name)
            built[name] = BuiltEngine(name, dest / name, dest, "skipped", "skipped")
            continue
        built[name] = BUILDERS[name](config)
    return built
