"""Command-line interfaces for generation, part editing and low-poly refinement."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

REPOSITORY = Path(__file__).resolve().parents[1]


def generate(arguments, *, reference="rendered", prepare=False, alpha_mode="OPAQUE"):
    """Generate from prepared inputs, optionally rebuilding geometry and base PBR.

    References must be absolute world-space normals in linear Blender Z-up,
    aligned with the RGB camera. Generated references require conversion metadata.
    """
    from neuralcarving import infer

    if reference not in ("rendered", "generated"):
        raise ValueError("reference must be rendered or generated")
    if prepare and reference == "generated":
        raise ValueError(
            "Prepare geometry/PBR first, then supply the generated reference and conversion metadata"
        )
    if prepare:
        from neuralcarving.prepare_pbr import main as prepare_pbr

        source = Path(arguments.inputs) / "inputs" / arguments.uid
        output = Path(arguments.workdir) / "assets" / arguments.uid
        if output.exists():
            raise FileExistsError("Fresh preparation requires a new asset directory")
        subprocess.run(
            [
                os.environ.get("BLENDER_PATH", "blender"),
                "-t",
                "4",
                "-b",
                "--python-exit-code",
                "1",
                "-P",
                str(REPOSITORY / "scripts/prepare_geometry.py"),
                "--",
                "--input",
                str(source),
                "--out",
                str(output),
            ],
            check=True,
        )
        prepare_pbr(arguments)
    infer.run(arguments, generated_reference=reference == "generated")
    return publish(
        Path(arguments.workdir)
        / "assets"
        / arguments.uid
        / "textured_sep_normal_diffusion.glb",
        alpha_mode,
    )


def publish(source, alpha_mode="OPAQUE"):
    """Write a public export beside the preserved numerical-backend artifact."""
    from neuralcarving.export import export_glb

    result = export_glb(source, source.parent / "public.glb", alpha_mode=alpha_mode)
    print(result["path"])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("generate", "Generate PBR and residual normal textures"),
        ("edit", "Edit a prepared part mask using RGB and normal references"),
        ("refine", "Transfer reference appearance to fixed low-poly geometry"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument(
            "--config",
            required=True,
            type=Path,
            help="JSON arguments with explicit model and input paths",
        )
        command.add_argument(
            "--alpha-mode",
            choices=("OPAQUE", "BLEND"),
            default="OPAQUE",
            help="Public export policy; BLEND selects the historical rendering protocol",
        )
        if name == "generate":
            command.add_argument(
                "--reference", choices=("rendered", "generated"), default="rendered"
            )
            command.add_argument(
                "--prepare",
                action="store_true",
                help="Rebuild geometry and base PBR from supplied inputs",
            )
    options = parser.parse_args(argv)
    values = json.loads(options.config.read_text())
    if not isinstance(values, dict):
        parser.error("Configuration must be a JSON object")
    if options.command == "generate":
        arguments = SimpleNamespace(
            **dict({"method": "D16_MS", "limit": None, "shard": 0}, **values)
        )
        generate(
            arguments,
            reference=options.reference,
            prepare=options.prepare,
            alpha_mode=options.alpha_mode,
        )
    elif options.command == "edit":
        from neuralcarving.editing import run

        values.setdefault("control", "masked")
        values["out"] = Path(values["out"])
        run(SimpleNamespace(**values))
        publish(values["out"] / (values["control"] + ".glb"), options.alpha_mode)
    else:
        from neuralcarving.refinement import run

        run(SimpleNamespace(**values))
        publish(Path(values["out"]) / "generated.glb", options.alpha_mode)


if __name__ == "__main__":
    main()
