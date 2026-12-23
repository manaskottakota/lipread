import http.client
import json
import threading
from pathlib import Path
from lipread.web import make_server

def test_studio_api_and_clip_cleanup():
    paths = []
    def predict(path):
        assert path.read_bytes() == b"video"
        paths.append(path)
        return "test prediction"
    server = make_server(Path(__file__).parents[1] / "web", predict, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_port
        conn = http.client.HTTPConnection("127.0.0.1", port)
        conn.request("GET", "/")
        response = conn.getresponse()
        assert response.status == 200
        assert b"LipRead" in response.read()
        conn.request("GET", "/api/status")
        response = conn.getresponse()
        assert json.loads(response.read()) == {"ready": True}
        conn.request("POST", "/api/predict", body=b"video", headers={"Content-Type": "video/webm"})
        response = conn.getresponse()
        assert response.status == 403
        response.read()
        headers = {"Origin": f"http://127.0.0.1:{port}", "Content-Type": "video/webm"}
        conn.request("POST", "/api/predict", body=b"video", headers=headers)
        response = conn.getresponse()
        assert response.status == 200
        assert json.loads(response.read()) == {"text": "test prediction"}
        assert paths and not paths[0].exists()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
