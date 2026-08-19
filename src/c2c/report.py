from pathlib import Path
from jinja2 import Environment, FileSystemLoader, select_autoescape


def render_certification_report(gate_results: dict, output_path: Path) -> None:
    env = Environment(
        loader=FileSystemLoader(str(Path(__file__).parent / "templates")),
        autoescape=select_autoescape(["html"]),
    )
    template = env.get_template("certification_report.html.j2")
    html = template.render(**gate_results)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
