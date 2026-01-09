import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "2"
os.environ["ABSL_LOGGING_MIN_LEVEL"] = "2"

import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List

import numpy as np
import pygame
import cv2
import mediapipe as mp

# ✅ Mixer estéreo antes de pygame.init()
pygame.mixer.pre_init(44100, -16, 2, 512)


# ============================
# CONFIG
# ============================

@dataclass(frozen=True)
class GameConfig:
    width: int = 1280
    height: int = 720
    fps: int = 60

    # Cámara
    camera_index: int = 0
    cam_width: int = 640
    cam_height: int = 480

    # Tracking
    detection_every_n_frames: int = 1
    smooth_alpha: float = 0.28
    lost_hand_timeout_s: float = 0.6

    # Pinch (pulgar + índice)
    pinch_threshold: float = 0.055     # ajusta 0.045–0.070 según tu cámara
    pinch_debounce_s: float = 0.06

    # “Tocar cuerdas” cuando cruzas una línea
    string_cooldown_s: float = 0.09    # evita spam cuando tiemblas sobre una cuerda

    # ✅ “Sabor” en el sonido: delay + spacing (arpegio al cruzar varias)
    note_trigger_delay_s: float = 0.020
    multi_cross_spacing_s: float = 0.022

    # Visual
    show_cam_inset: bool = True        # tecla V para ON/OFF
    mirror_mode: bool = True           # ✅ selfie espejo
    use_mouse_fallback: bool = True    # si se pierde mano, mouse mueve la bolita

    # Audio
    sample_rate: int = 44100
    note_len_s: float = 0.52
    note_volume: float = 0.92


# ============================
# AUDIO: cuerda pulsada (Karplus-Strong) + cache
# ============================

class HarpAudio:
    def __init__(self, cfg: GameConfig):
        self.cfg = cfg
        self.cache: Dict[str, pygame.mixer.Sound] = {}

    # ---------- filtros simples (resonador) ----------
    def _resonator(self, x: np.ndarray, freq: float, Q: float, gain: float) -> np.ndarray:
        """Resonador IIR simple para dar 'caja' (body) sin samples."""
        sr = float(self.cfg.sample_rate)
        w0 = 2.0 * math.pi * (freq / sr)
        r = math.exp(-math.pi * (freq / (Q * sr)))
        a1 = 2.0 * r * math.cos(w0)
        a2 = -(r * r)
        b0 = (1.0 - r) * gain

        y = np.zeros_like(x, dtype=np.float32)
        y1 = 0.0
        y2 = 0.0
        for i in range(len(x)):
            y0 = b0 * float(x[i]) + a1 * y1 + a2 * y2
            y2 = y1
            y1 = y0
            y[i] = y0
        return y

    def _tilt_bright(self, x: np.ndarray, hp: float = 0.985) -> np.ndarray:
        """Filtro tipo highpass/tilt: más brillo (realce de agudos)."""
        y = np.empty_like(x, dtype=np.float32)
        prev = 0.0
        for i in range(len(x)):
            cur = float(x[i])
            y[i] = cur - hp * prev
            prev = cur
        return y

    def _karplus(self, freq: float, length_s: float, brightness: float, detune_cents: float = 0.0) -> np.ndarray:
        """
        Karplus-Strong brillante:
        - excitation 'pluck' con tilt
        - menos damping para conservar armónicos
        - pick-position (comb suave) para timbre de cuerda real
        """
        sr = self.cfg.sample_rate
        n = int(sr * length_s)

        # frecuencia detune (cents)
        f = freq * (2.0 ** (detune_cents / 1200.0))

        # longitud del delay line
        L = max(2, int(sr / max(40.0, f)))

        # --- excitación: ruido + click corto + tilt brillante ---
        rng = np.random.default_rng(12345)
        buf = rng.uniform(-1, 1, L).astype(np.float32)

        # “click” inicial (ataque)
        buf[0] += 1.2
        if L > 1:
            buf[1] += 0.6

        # tilt para más brillo
        buf = self._tilt_bright(buf, hp=0.97 + 0.02 * brightness).astype(np.float32)

        # pick position (comb suave): cancela ciertas bandas -> timbre de arpa
        pick_pos = 0.18 + 0.22 * (1.0 - brightness)  # brillante -> pick más cercano al extremo
        d = max(1, int(L * pick_pos))
        comb = buf.copy()
        comb[d:] -= 0.55 * buf[:-d]
        buf = comb

        # parámetros de brillo: menos amortiguación => más armónicos
        decay = 0.9968 + 0.0010 * brightness   # 0.9968..0.9978
        damp  = 0.42  + 0.10   * (1.0 - brightness)  # brillante -> menos promedio (más agudos)

        out = np.zeros(n, dtype=np.float32)

        for i in range(n):
            s0 = buf[i % L]
            s1 = buf[(i + 1) % L]
            out[i] = s0

            # promedio “damped” (pero brillante)
            avg = (1.0 - damp) * s0 + damp * s1
            buf[i % L] = decay * avg

        # envelope (ataque rápido, release suave)
        t = np.linspace(0, length_s, n, dtype=np.float32)
        env = (1.0 - np.exp(-t * 70.0)) * np.exp(-t * (2.2 + 1.2 * brightness))
        out *= env

        # sparkle armónicos (additive MUY suave)
        # 2do y 3er armónico para “brillo” de arpa
        sparkle = (
            0.055 * brightness * np.sin(2 * math.pi * (2.0 * f) * t) * np.exp(-t * 7.5) +
            0.030 * brightness * np.sin(2 * math.pi * (3.0 * f) * t) * np.exp(-t * 9.0)
        ).astype(np.float32)
        out += sparkle

        # body resonances (caja)
        out += self._resonator(out, freq=520.0,  Q=1.6, gain=0.22)
        out += self._resonator(out, freq=1250.0, Q=2.0, gain=0.12)
        out += self._resonator(out, freq=2550.0, Q=2.2, gain=0.10)

        return out

    def _pluck(self, freq: float, length_s: float, volume: float) -> pygame.mixer.Sound:
        sr = self.cfg.sample_rate
        n = int(sr * length_s)

        # 2 cuerdas: una base y otra detune leve (chorus real)
        brightness = 0.92  # ✅ MÁS brillante (sube/baja 0.75..0.98)
        a = self._karplus(freq, length_s, brightness=brightness, detune_cents=0.0)
        b = self._karplus(freq, length_s, brightness=brightness, detune_cents=+3.0)

        out = 0.70 * a + 0.30 * b

        # mini reverb/delay corto (para “sabor”)
        d1 = int(sr * 0.028)
        d2 = int(sr * 0.052)
        wet = out.copy()
        if d1 < n:
            wet[d1:] += out[:-d1] * 0.28
        if d2 < n:
            wet[d2:] += out[:-d2] * 0.14

        # normalizar y aplicar volumen
        mx = float(np.max(np.abs(wet)) + 1e-6)
        wet = (wet / mx) * float(volume)

        # ✅ estéreo con micro ancho (Haas tiny delay)
        # izquierda: normal, derecha: delay de 7 samples
        delay_samp = 7
        L = wet
        R = np.zeros_like(wet)
        if delay_samp < n:
            R[delay_samp:] = wet[:-delay_samp]
        else:
            R[:] = wet

        stereo = np.stack([L, R], axis=1)
        stereo_i16 = np.int16(np.clip(stereo, -1, 1) * 32767)

        return pygame.mixer.Sound(buffer=stereo_i16.tobytes())

    def play(self, name: str, freq: float, volume: float):
        key = f"{name}@{freq:.2f}@{volume:.2f}"
        if key not in self.cache:
            self.cache[key] = self._pluck(freq, self.cfg.note_len_s, volume)
        self.cache[key].play()



# ============================
# HAND TRACKER (✅ espejo + SOLO un punto)
# ============================

class HandTracker:
    """
    ✅ espejo real:
      - flip frame ANTES de mediapipe
      - lo que ves == lo que detecta
    """
    def __init__(self, cfg: GameConfig):
        self.cfg = cfg
        self.cap = cv2.VideoCapture(cfg.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.cam_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.cam_height)

        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        self.frame_count = 0
        self.last_seen_t = 0.0
        self.last_pos: Optional[Tuple[float, float]] = None
        self.last_pinch: bool = False

        self.debug_frame_small: Optional[np.ndarray] = None
        self.debug_point: Optional[Tuple[int, int]] = None

    def close(self):
        try:
            self.hands.close()
        except Exception:
            pass
        try:
            self.cap.release()
        except Exception:
            pass

    def update(self) -> Tuple[Optional[Tuple[float, float]], bool]:
        ok, frame = self.cap.read()
        if not ok:
            self.debug_frame_small = None
            self.debug_point = None
            return None, False

        if self.cfg.mirror_mode:
            frame = cv2.flip(frame, 1)

        self.frame_count += 1

        small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
        self.debug_frame_small = small
        self.debug_point = None

        if (self.frame_count % self.cfg.detection_every_n_frames) != 0 and self.last_pos is not None:
            if time.time() - self.last_seen_t <= self.cfg.lost_hand_timeout_s:
                return self.last_pos, self.last_pinch
            return None, False

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks:
            if self.last_pos is not None and time.time() - self.last_seen_t <= self.cfg.lost_hand_timeout_s:
                return self.last_pos, False
            self.last_pos = None
            self.last_pinch = False
            return None, False

        lm = res.multi_hand_landmarks[0].landmark
        idx = lm[8]
        thb = lm[4]

        x = float(idx.x)
        y = float(idx.y)

        pinch_d = math.hypot(float(idx.x - thb.x), float(idx.y - thb.y))
        pinch = pinch_d < self.cfg.pinch_threshold

        px = int(x * 320)
        py = int(y * 240)
        self.debug_point = (px, py)

        self.last_seen_t = time.time()
        self.last_pos = (x, y)
        self.last_pinch = pinch
        return (x, y), pinch


# ============================
# SMOOTHER (EMA)
# ============================

class Smoother:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.pos: Optional[Tuple[float, float]] = None

    def update(self, target: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if target is None:
            return self.pos
        if self.pos is None:
            self.pos = target
            return self.pos
        self.pos = (
            self.pos[0] + (target[0] - self.pos[0]) * self.alpha,
            self.pos[1] + (target[1] - self.pos[1]) * self.alpha,
        )
        return self.pos


# ============================
# UI / LAYOUT
# ============================

class HarpLayout:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h

    def panel(self) -> pygame.Rect:
        return pygame.Rect(int(self.w * 0.15), int(self.h * 0.14), int(self.w * 0.70), int(self.h * 0.80))

    def strings_x(self, lanes: int) -> List[int]:
        p = self.panel()
        left = p.left + 70
        right = p.right - 70
        xs = []
        for i in range(lanes):
            t = i / (lanes - 1) if lanes > 1 else 0.5
            xs.append(int(left + t * (right - left)))
        return xs

    def pluck_y(self) -> int:
        p = self.panel()
        return int(p.top + p.height * 0.58)


# ============================
# GAME
# ============================

class NebulaHarp:
    def __init__(self, cfg: GameConfig):
        self.cfg = cfg

        pygame.init()

        init = pygame.mixer.get_init()
        if init is None or init[2] != 2:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            pygame.mixer.init(cfg.sample_rate, -16, 2, 512)

        self.screen = pygame.display.set_mode((cfg.width, cfg.height))
        pygame.display.set_caption("Nebula Harp — Pentatonic (MediaPipe + Pygame)")
        self.clock = pygame.time.Clock()

        self.tracker = HandTracker(cfg)
        self.smoother = Smoother(cfg.smooth_alpha)
        self.audio = HarpAudio(cfg)

        self.layout = HarpLayout(cfg.width, cfg.height)

        # pentatónica mayor (C D E G A)
        self.note_names = ["C", "D", "E", "G", "A"]
        self.note_freqs = [261.63, 293.66, 329.63, 392.00, 440.00]
        self.lanes = len(self.note_names)

        self.show_cam = cfg.show_cam_inset

        panel = self.layout.panel()
        self.cursor_x = (panel.left + panel.right) * 0.5
        self.cursor_y = self.layout.pluck_y()
        self.last_cursor_x: Optional[float] = None

        self.prev_pinch = False
        self.last_pinch_t = 0.0

        self.last_string_hit: List[float] = [0.0] * self.lanes

        # ✅ cola de notas para delay/spacing
        self.pending: List[Tuple[float, int]] = []  # (play_at, string_index)

        self.font_title = pygame.font.SysFont("poppins", 30, bold=True)
        self.font_small = pygame.font.SysFont("poppins", 14)

    def close(self):
        self.tracker.close()
        pygame.quit()

    def run(self):
        try:
            while True:
                dt = self.clock.tick(self.cfg.fps) / 1000.0
                fps = self.clock.get_fps()
                self._events()
                self._update(dt)
                self._draw(fps)
        finally:
            self.close()

    def _events(self):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                raise SystemExit
            if ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    raise SystemExit
                if ev.key == pygame.K_v:
                    self.show_cam = not self.show_cam

    def _schedule_string(self, i: int, extra_delay: float = 0.0):
        now = time.time()
        if now - self.last_string_hit[i] < self.cfg.string_cooldown_s:
            return
        self.last_string_hit[i] = now
        self.pending.append((now + self.cfg.note_trigger_delay_s + extra_delay, i))

    def _process_pending(self):
        now = time.time()
        keep = []
        for play_at, i in self.pending:
            if now >= play_at:
                self.audio.play(self.note_names[i], self.note_freqs[i], self.cfg.note_volume)
            else:
                keep.append((play_at, i))
        self.pending = keep

    def _update(self, dt: float):
        self._process_pending()

        pos, pinch = self.tracker.update()
        smooth = self.smoother.update(pos)

        panel = self.layout.panel()
        xs = self.layout.strings_x(self.lanes)
        self.cursor_y = self.layout.pluck_y()

        if smooth is not None:
            x = panel.left + smooth[0] * panel.width
            self.cursor_x = max(xs[0], min(xs[-1], x))
        else:
            if self.cfg.use_mouse_fallback:
                mx, _ = pygame.mouse.get_pos()
                self.cursor_x = max(xs[0], min(xs[-1], mx))

        now = time.time()
        pinch_rise = pinch and (not self.prev_pinch) and (now - self.last_pinch_t) >= self.cfg.pinch_debounce_s
        self.prev_pinch = pinch

        if pinch_rise:
            self.last_pinch_t = now
            nearest = min(range(self.lanes), key=lambda i: abs(self.cursor_x - xs[i]))
            self._schedule_string(nearest, extra_delay=0.0)

        # ✅ cruzar cuerdas mientras mantienes pinch (como tu video)
        if pinch and self.last_cursor_x is not None:
            a = self.last_cursor_x
            b = self.cursor_x
            if a != b:
                direction = 1 if b > a else -1
                crossed_indices = []

                if direction == 1:
                    for i, sx in enumerate(xs):
                        if a < sx <= b:
                            crossed_indices.append(i)
                else:
                    for i in range(len(xs) - 1, -1, -1):
                        sx = xs[i]
                        if a > sx >= b:
                            crossed_indices.append(i)

                for k, i in enumerate(crossed_indices):
                    self._schedule_string(i, extra_delay=k * self.cfg.multi_cross_spacing_s)

        self.last_cursor_x = self.cursor_x

    def _draw_cam_inset(self):
        if not self.show_cam:
            return
        if self.tracker.debug_frame_small is None:
            return

        frame = self.tracker.debug_frame_small
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ✅ FIX: NO rot90 -> usar swapaxes para que (x,y) coincida con el punto
        surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
        surf = pygame.transform.smoothscale(surf, (320, 240))

        inset = pygame.Surface((332, 252), pygame.SRCALPHA)
        pygame.draw.rect(inset, (255, 255, 255, 60), (0, 0, 332, 252), border_radius=16)
        inset.blit(surf, (6, 6))

        if self.tracker.debug_point:
            px, py = self.tracker.debug_point
            pygame.draw.circle(inset, (120, 255, 170, 220), (6 + px, 6 + py), 7)
            pygame.draw.circle(inset, (255, 255, 255, 240), (6 + px, 6 + py), 3)

        self.screen.blit(inset, (self.cfg.width - 352, 18))

    def _draw(self, fps: float):
        # fondo simple
        self.screen.fill((8, 10, 22))
        for _ in range(120):
            x = int((time.time() * 15 + _ * 97) % self.cfg.width)
            y = int((_ * 53) % self.cfg.height)
            pygame.draw.circle(self.screen, (200, 200, 255), (x, y), 1)

        panel = self.layout.panel()
        xs = self.layout.strings_x(self.lanes)

        pygame.draw.rect(self.screen, (10, 12, 20), panel, border_radius=28)
        pygame.draw.rect(self.screen, (255, 255, 255), panel, width=2, border_radius=28)

        top = panel.top + 40
        bot = panel.bottom - 90
        for sx in xs:
            pygame.draw.line(self.screen, (220, 230, 255), (sx, top), (sx, bot), 2)

        for i, sx in enumerate(xs):
            t = self.font_small.render(self.note_names[i], True, (230, 240, 255))
            self.screen.blit(t, (sx - t.get_width() // 2, bot + 18))

        # bolita única
        pygame.draw.circle(self.screen, (255, 255, 255), (int(self.cursor_x), int(self.cursor_y)), 7)
        pygame.draw.circle(self.screen, (120, 255, 170), (int(self.cursor_x), int(self.cursor_y)), 16, 3)

        title = self.font_title.render("NEBULA HARP (Pentatonic + MediaPipe)", True, (240, 245, 255))
        self.screen.blit(title, (18, 12))
        txt = self.font_small.render(
            "Pinch (pulgar+índice) para tocar — Mueve horizontal y cruza cuerdas — V: cámara — ESC salir",
            True, (190, 205, 240)
        )
        self.screen.blit(txt, (18, 52))
        self.screen.blit(self.font_small.render(f"FPS: {fps:.0f}", True, (190, 205, 240)), (18, 72))

        self._draw_cam_inset()
        pygame.display.flip()


def main():
    cfg = GameConfig(
        width=1280,
        height=720,
        fps=60,
        camera_index=0,
        mirror_mode=True,
        show_cam_inset=True,
        pinch_threshold=0.055,
        note_trigger_delay_s=0.020,      # ✅ delay sabor
        multi_cross_spacing_s=0.022,     # ✅ spacing al cruzar varias
    )
    NebulaHarp(cfg).run()


if __name__ == "__main__":
    main()
