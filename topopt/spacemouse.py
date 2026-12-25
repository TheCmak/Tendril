"""3Dconnexion SpaceMouse reader over raw HID. No vendor driver needed; hot-plug safe."""
import struct
import threading
import time

# 3Dconnexion's own vendor id, plus older models sold under Logitech's
VID = 0x256F
LOGI = {0xC603, 0xC605, 0xC606, 0xC621, 0xC623, 0xC625, 0xC626, 0xC627, 0xC628, 0xC629, 0xC62B}
FULL = 350.0


def is_spacemouse(d):
    if not (d["vendor_id"] == VID or (d["vendor_id"] == 0x046D and d["product_id"] in LOGI)):
        return False
    # Windows exposes several collections; only the multi-axis one (1/8) carries motion
    return (d.get("usage_page"), d.get("usage")) in ((1, 8), (0, 0), (None, None))


class State:
    def __init__(self):
        self.t, self.r, self.buttons = [0.0] * 3, [0.0] * 3, 0

    def feed(self, data):
        """Apply one HID report; returns True if anything changed.
        Output axes: X right, Y up, Z toward the user (raw reports are X right, Y toward, Z down)."""
        data = bytes(data)
        if not data:
            return False
        rid, body = data[0], data[1:]
        ax = lambda b: (lambda x, y, z: [x / FULL, -z / FULL, y / FULL])(*struct.unpack("<3h", b[:6]))
        if rid == 1 and len(body) >= 6:
            self.t = ax(body)
            if len(body) >= 12:
                self.r = ax(body[6:12])
        elif rid == 2 and len(body) >= 6:
            self.r = ax(body)
        elif rid == 3 and body:
            self.buttons = int.from_bytes(body[:4], "little")
        else:
            return False
        return True


class Reader(threading.Thread):
    """Calls on_event(dict) for motion ('sm') and connection changes ('sm_status')."""

    def __init__(self, on_event):
        super().__init__(daemon=True)
        self.on_event = on_event
        self.status = dict(type="sm_status", connected=False, name=None, error=None)

    def _set(self, **k):
        new = {**self.status, **k}
        if new != self.status:
            self.status = new
            self.on_event(new)

    def run(self):
        try:
            import hid
        except ImportError as e:
            self._set(error=f"hidapi not available: {e}")
            return
        while True:
            try:
                found = [d for d in hid.enumerate() if is_spacemouse(d)]
            except Exception as e:
                self._set(connected=False, error=str(e))
                found = []
            if not found:
                self._set(connected=False, name=None, error=None)
                time.sleep(2)
                continue
            dev = hid.device()
            try:
                dev.open_path(found[0]["path"])
            except Exception:
                self._set(connected=False, name=found[0].get("product_string"),
                          error="Found, but access was refused. On Linux run: ./start.sh --spacemouse-setup")
                time.sleep(3)
                continue
            self._set(connected=True, name=found[0].get("product_string") or "SpaceMouse", error=None)
            st, last, dirty = State(), 0.0, False
            try:
                while True:
                    data = dev.read(64, 20)
                    if data:
                        before = st.buttons
                        dirty = st.feed(data) or dirty
                        if st.buttons != before:
                            last = 0.0
                    now = time.monotonic()
                    if dirty and now - last > 0.012:
                        self.on_event(dict(type="sm", t=st.t, r=st.r, b=st.buttons))
                        last, dirty = now, False
            except Exception:
                self.on_event(dict(type="sm", t=[0, 0, 0], r=[0, 0, 0], b=0))
                self._set(connected=False, name=None)
            finally:
                dev.close()
