"""Local synthetic visual interaction demo. No central learner is connected."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qs, urlsplit

from .lifelong import atomic_write, envelope, local_path, secure_directory, unwrap, writer_lock

COLORS = {"red": (220, 55, 65), "blue": (48, 112, 220), "green": (35, 155, 95)}
SHAPES = ("circle", "square", "triangle")
SIZE = 9
BACKGROUND = (245, 247, 250)
MAX_EVENTS = 2000


def stimulus(color, shape):
    """Return a row-major RGB raster. Semantic controls stay outside the adapter."""
    if color not in COLORS or shape not in SHAPES:
        raise ValueError("Неизвестный цвет или форма")
    rows = []
    for y in range(SIZE):
        row = []
        for x in range(SIZE):
            inside = (x - 4) ** 2 + (y - 4) ** 2 <= 12 if shape == "circle" else (
                2 <= x <= 6 and 2 <= y <= 6 if shape == "square" else
                1 <= y <= 7 and abs(x - 4) <= (y - 1) // 2)
            row.append(list(COLORS[color] if inside else BACKGROUND))
        rows.append(row)
    return {"width": SIZE, "height": SIZE, "rgb": rows}


class LearnerAdapter(Protocol):
    """Only pixels and founder feedback enter the learner. State must be JSON-safe."""

    def observe(self, pixels: dict) -> None: ...
    def respond(self) -> object: ...  # None means unavailable or unknown
    def feedback(self, label: str) -> None: ...
    def snapshot(self) -> dict: ...
    def restore(self, state: dict) -> None: ...


class EmptyAdapter:
    """Explicit stub. It has no learning mechanism or vocabulary."""

    def observe(self, pixels):
        pass

    def respond(self):
        return None

    def feedback(self, label):
        pass

    def snapshot(self):
        return {}

    def restore(self, state):
        if state != {}:
            raise ValueError("Недопустимое состояние пустого адаптера")


ADAPTER_ID = "empty-demo-v1"


class DemoSession:
    """Synthetic UI journal, separate from the lifelong runtime and its instances."""
    def __init__(self):
        self.adapter: LearnerAdapter = EmptyAdapter()
        self.events = []
        self.current = None

    def action(self, kind, data):
        if len(self.events) >= MAX_EVENTS:
            raise ValueError("Достигнут лимит событий демо")
        if kind == "observe":
            if type(data) is not dict or set(data) != {"color", "shape"}:
                raise ValueError("Нужны цвет и форма")
            pixels = stimulus(data["color"], data["shape"])
            self.adapter.observe(pixels)
            self.current = dict(data)
            event = {"kind": kind, "stimulus": pixels, "controls": dict(data)}
        elif kind == "respond" and data is None and self.current is not None:
            event = {"kind": kind, "response": self.adapter.respond()}
        elif kind == "feedback" and self.current is not None:
            if type(data) is not str or not 1 <= len(data.strip()) <= 80 or "\n" in data:
                raise ValueError("Метка должна содержать от 1 до 80 символов")
            label = data.strip()
            self.adapter.feedback(label)
            event = {"kind": kind, "label": label}
        else:
            raise ValueError("Сначала покажите наблюдение")
        self.events.append(event)

    def view(self):
        response = next((e["response"] for e in reversed(self.events) if e["kind"] == "respond"), None)
        # A new observation invalidates responses to previous observations.
        if self.events and self.events[-1]["kind"] == "observe":
            response = None
        elif self.current is not None:
            for event in reversed(self.events):
                if event["kind"] == "observe":
                    response = None
                    break
                if event["kind"] == "respond":
                    response = event["response"]
                    break
        return {"current": self.current, "stimulus": stimulus(**self.current) if self.current else None,
                "response": response, "count": len(self.events), "events": self.events}

    def snapshot(self):
        return {"schema": 1, "adapter": ADAPTER_ID, "state": self.adapter.snapshot(),
                "events": self.events}

    @classmethod
    def restore(cls, value):
        if (type(value) is not dict or set(value) != {"schema", "adapter", "state", "events"}
                or type(value["schema"]) is not int or value["schema"] != 1
                or value["adapter"] != ADAPTER_ID or type(value["events"]) is not list
                or len(value["events"]) > MAX_EVENTS):
            raise ValueError("Неизвестный формат демо")
        session = cls()
        session.adapter.restore(value["state"])
        # Rebuild only the UI journal. Never replay observations into the restored learner.
        for event in value["events"]:
            if type(event) is not dict:
                raise ValueError("Повреждён журнал")
            kind = event.get("kind")
            if kind == "observe" and set(event) == {"kind", "stimulus", "controls"}:
                controls = event["controls"]
                if (type(controls) is not dict or set(controls) != {"color", "shape"}
                        or event["stimulus"] != stimulus(**controls)):
                    raise ValueError("Повреждено наблюдение")
                session.current = dict(controls)
            elif kind == "respond" and set(event) == {"kind", "response"}:
                if session.current is None or event["response"] is not None:
                    raise ValueError("Недопустимый ответ пустого адаптера")
            elif kind == "feedback" and set(event) == {"kind", "label"}:
                label = event["label"]
                if session.current is None or type(label) is not str or not 1 <= len(label.strip()) <= 80 or "\n" in label:
                    raise ValueError("Недопустимая метка")
            else:
                raise ValueError("Неизвестное событие")
            session.events.append(event)
        return session


class DemoStore:
    def __init__(self, directory):
        self.directory = local_path(directory)
        secure_directory(self.directory, create=True)
        self.path = self.directory / "demo-ui.json"

    def load(self):
        if not self.path.exists() and not self.path.is_symlink():
            return DemoSession()
        return DemoSession.restore(unwrap(self.path, "demo"))

    def save(self, session):
        atomic_write(self.path, envelope(session.snapshot(), "demo"))


PAGE = Path(__file__).with_name("learning_ui.html")


def make_server(port, store):
    session = store.load()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # Do not log labels or requests.

        def send_data(self, status, body, content_type="application/json; charset=utf-8"):
            if content_type.startswith("application/json"):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def allowed_host(self):
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}",
                                                f"localhost:{self.server.server_port}")

        def do_GET(self):
            if not self.allowed_host():
                return self.send_data(403, {"error": "Недопустимый адрес"})
            path = urlsplit(self.path)
            try:
                if path.path == "/":
                    return self.send_data(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if path.path == "/api/state":
                    return self.send_data(200, session.view())
                if path.path == "/api/stimulus":
                    query = parse_qs(path.query, strict_parsing=True)
                    if set(query) != {"color", "shape"} or any(len(v) != 1 for v in query.values()):
                        raise ValueError("Неверные параметры")
                    return self.send_data(200, stimulus(query["color"][0], query["shape"][0]))
                return self.send_data(404, {"error": "Страница не найдена"})
            except (ValueError, TypeError):
                return self.send_data(400, {"error": "Неверные параметры"})

        def do_POST(self):
            nonlocal session
            if self.path != "/api/action":
                return self.send_data(404, {"error": "Страница не найдена"})
            if (not self.allowed_host() or self.headers.get("Origin") != "http://" + str(self.headers.get("Host"))
                    or self.headers.get_content_type() != "application/json"):
                return self.send_data(403, {"error": "Запрос запрещён"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2048:
                    raise ValueError("Недопустимый размер запроса")
                data = json.loads(self.rfile.read(size))
                if type(data) is not dict or set(data) != {"kind", "data"}:
                    raise ValueError("Неверный запрос")
                kind = data["kind"]
                if kind == "save" and data["data"] is None:
                    store.save(session)
                elif kind == "reload" and data["data"] is None:
                    session = store.load()
                elif kind in ("observe", "respond", "feedback"):
                    session.action(kind, data["data"])
                else:
                    raise ValueError("Неизвестное действие")
                return self.send_data(200, session.view())
            except (ValueError, TypeError, OSError, UnicodeError) as exc:
                return self.send_data(400, {"error": str(exc)})

    return HTTPServer(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальное синтетическое демо Digital Seed")
    parser.add_argument("--state", required=True, type=Path, help="Новый или существующий каталог демо вне Git")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    store = DemoStore(args.state)
    with writer_lock(store.directory):
        with make_server(args.port, store) as server:
            print(f"Демо: http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
