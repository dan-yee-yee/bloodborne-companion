"""CSRF / DNS-rebinding guard on the local API: Host, Origin, Sec-Fetch-Site and POST Content-Type checks.
Runs an in-test server on port 0 (no poll threads, no game, no 8765)."""
import http.client, os, sys, threading, unittest
sys.path.insert(0, os.path.dirname(__file__))
import server


class GuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.H)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, headers=None, body=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h = {"Host": host or f"127.0.0.1:{self.port}"}
        h.update(headers or {})
        c.request(method, "/speed", body=body, headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, dict(r.getheaders()), data

    def test_get_local_host_ok(self):
        self.assertEqual(self.req("GET")[0], 200)

    def test_get_localhost_name_ok(self):
        self.assertEqual(self.req("GET", host=f"localhost:{self.port}")[0], 200)

    def test_get_evil_host_refused(self):
        self.assertEqual(self.req("GET", host=f"evil.example:{self.port}")[0], 403)

    def test_get_cross_origin_refused(self):
        self.assertEqual(self.req("GET", {"Origin": "https://evil.example"})[0], 403)

    def test_get_null_origin_refused(self):
        self.assertEqual(self.req("GET", {"Origin": "null"})[0], 403)

    def test_get_cross_site_fetch_refused(self):
        self.assertEqual(self.req("GET", {"Sec-Fetch-Site": "cross-site"})[0], 403)

    def test_post_text_plain_refused(self):
        self.assertEqual(self.req("POST", {"Content-Type": "text/plain"}, body="{}")[0], 415)

    def test_post_json_with_charset_allowed(self):
        st = self.req("POST", {"Content-Type": "application/json; charset=utf-8"}, body="{}")[0]
        self.assertNotIn(st, (403, 415))

    def test_post_empty_body_no_content_type_allowed(self):
        st = self.req("POST", body=None)[0]
        self.assertNotIn(st, (403, 415))

    def test_post_origin_local_json_allowed(self):
        st = self.req("POST", {"Origin": f"http://127.0.0.1:{self.port}",
                               "Content-Type": "application/json"}, body="{}")[0]
        self.assertNotEqual(st, 403)

    def test_options_405_no_cors(self):
        st, headers, _ = self.req("OPTIONS", {"Origin": "https://evil.example"})
        self.assertEqual(st, 405)
        self.assertFalse(any(k.lower().startswith("access-control-") for k in headers))


if __name__ == "__main__":
    unittest.main()
