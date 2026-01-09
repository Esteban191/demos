import math
import random
import time
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
import pygame

# Webcam + MediaPipe
import cv2
import mediapipe as mp


# ----------------------------
# Config
# ----------------------------

@dataclass(frozen=True)
class GameConfig:
    width: int = 1280
    height: int = 720
    fps: int = 60

    # Cámara
    camera_index: int = 0
    cam_width: int = 640
    cam_height: int = 480
    detection_every_n_frames: int = 1  # sube a 2/3 si te baja FPS

    # Control
    smooth_alpha: float = 0.22
    hand_deadzone: float = 0.02
    lost_hand_timeout_s: float = 0.7

    # Gameplay base
    start_lives: int = 3
    spawn_orb_per_s: float = 2.2
    spawn_mine_per_s: float = 1.2
    spawn_comet_per_s: float = 0.25
    spawn_alien_per_s: float = 0.22  # NUEVO

    orb_score: int = 10
    comet_score: int = 50
    alien_score: int = 35
    mine_damage: int = 1

    # Powerups
    shield_duration_s: float = 5.0
    magnet_duration_s: float = 3.5
    magnet_radius_px: float = 220.0
    magnet_pull: float = 520.0

    # Velocidades
    base_fall_speed: float = 240.0
    fall_speed_variation: float = 220.0

    # Dificultad progresiva
    difficulty_ramp_per_min: float = 0.20

    # Visual
    bloom_strength: float = 0.9
    show_crosshair: bool = True


# ----------------------------
# Math helpers
# ----------------------------

def clamp(v: float, a: float, b: float) -> float:
    return max(a, min(b, v))

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def length(x: float, y: float) -> float:
    return math.sqrt(x * x + y * y)


# ----------------------------
# Visual helpers
# ----------------------------

def make_radial_glow(radius: int, color: Tuple[int, int, int], power: float = 2.0) -> pygame.Surface:
    size = radius * 2
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    cx, cy = radius, radius
    for y in range(size):
        for x in range(size):
            dx, dy = x - cx, y - cy
            d = math.sqrt(dx * dx + dy * dy) / radius
            if d <= 1.0:
                a = int(255 * ((1.0 - d) ** power))
                surf.set_at((x, y), (color[0], color[1], color[2], a))
    return surf


class Starfield:
    def __init__(self, w: int, h: int, seed: int = 7):
        self.w, self.h = w, h
        rnd = random.Random(seed)
        self.layers = []
        for layer in range(3):
            stars = []
            count = 80 + layer * 70
            for _ in range(count):
                x = rnd.random() * w
                y = rnd.random() * h
                r = 1 + layer
                speed = 12 + layer * 18
                tw = rnd.random() * 2 * math.pi
                stars.append([x, y, r, speed, tw])
            self.layers.append(stars)

        self.nebula = pygame.Surface((w, h))
        self._render_nebula()

    def _render_nebula(self):
        w, h = self.w, self.h
        arr = np.zeros((h, w, 3), dtype=np.uint8)

        for y in range(h):
            t = y / (h - 1)
            r = int(10 + 15 * (1 - t))
            g = int(14 + 18 * (1 - t))
            b = int(28 + 45 * (1 - t))
            arr[y, :, :] = (r, g, b)

        rng = np.random.default_rng(123)
        noise = rng.normal(0, 1, (h, w)).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), 18)
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)

        neb_r = (noise * 40).astype(np.uint8)
        neb_g = (noise * 18).astype(np.uint8)
        neb_b = (noise * 55).astype(np.uint8)

        arr[:, :, 0] = np.clip(arr[:, :, 0] + neb_r, 0, 255)
        arr[:, :, 1] = np.clip(arr[:, :, 1] + neb_g, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] + neb_b, 0, 255)

        pygame.surfarray.blit_array(self.nebula, arr.swapaxes(0, 1))

    def update(self, dt: float):
        for li, stars in enumerate(self.layers):
            for s in stars:
                s[4] += dt * (0.9 + li * 0.35)
                s[1] += s[3] * dt
                if s[1] > self.h + 10:
                    s[1] = -10
                    s[0] = random.random() * self.w

    def draw(self, surf: pygame.Surface):
        surf.blit(self.nebula, (0, 0))
        for li, stars in enumerate(self.layers):
            for x, y, r, _, tw in stars:
                twi = 0.5 + 0.5 * math.sin(tw)
                col = (int(180 + 70 * twi), int(180 + 70 * twi), 255)
                pygame.draw.circle(surf, col, (int(x), int(y)), r)


# ----------------------------
# Camera + Hand tracking
# ----------------------------

class HandTracker:
    """
    Posición (x,y) normalizada 0..1 de la punta del índice (landmark 8).
    Devuelve None si no detecta mano.
    """
    def __init__(self, cfg: GameConfig):
        self.cfg = cfg
        self.cap = cv2.VideoCapture(cfg.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.cam_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.cam_height)

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.frame_count = 0
        self.last_seen_time = 0.0
        self.last_pos: Optional[Tuple[float, float]] = None

        self.debug_frame_small: Optional[np.ndarray] = None
        self.debug_landmarks: Optional[List[Tuple[int, int]]] = None
        self.debug_connections: Optional[List[Tuple[int, int]]] = None

        self._connections = list(self.mp_hands.HAND_CONNECTIONS)

    def close(self):
        try:
            self.hands.close()
        except Exception:
            pass
        try:
            self.cap.release()
        except Exception:
            pass

    def update(self) -> Optional[Tuple[float, float]]:
        ok, frame = self.cap.read()
        if not ok:
            self.debug_frame_small = None
            self.debug_landmarks = None
            self.debug_connections = None
            return None

        frame = cv2.flip(frame, 1)  # espejo natural
        self.frame_count += 1

        small = cv2.resize(frame, (360, 270), interpolation=cv2.INTER_AREA)
        small = cv2.convertScaleAbs(small, alpha=1.08, beta=8)

        self.debug_frame_small = small
        self.debug_landmarks = None
        self.debug_connections = None

        if (self.frame_count % self.cfg.detection_every_n_frames) != 0 and self.last_pos is not None:
            if time.time() - self.last_seen_time <= self.cfg.lost_hand_timeout_s:
                return self.last_pos
            return None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks:
            if self.last_pos is not None and (time.time() - self.last_seen_time <= self.cfg.lost_hand_timeout_s):
                return self.last_pos
            self.last_pos = None
            return None

        lm = res.multi_hand_landmarks[0].landmark
        idx = lm[8]

        x = float(idx.x)
        y = float(idx.y)

        h0, w0 = small.shape[:2]
        pts = []
        for i in range(21):
            px = int(lm[i].x * w0)
            py = int(lm[i].y * h0)
            pts.append((px, py))

        self.debug_landmarks = pts
        self.debug_connections = self._connections

        self.last_seen_time = time.time()
        self.last_pos = (x, y)
        return (x, y)


class PointerSmoother:
    def __init__(self, alpha: float, deadzone: float):
        self.alpha = alpha
        self.deadzone = deadzone
        self.pos: Optional[Tuple[float, float]] = None

    def update(self, target: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if target is None:
            return self.pos

        if self.pos is None:
            self.pos = target
            return self.pos

        dx = target[0] - self.pos[0]
        dy = target[1] - self.pos[1]
        if abs(dx) < self.deadzone:
            dx = 0.0
        if abs(dy) < self.deadzone:
            dy = 0.0

        self.pos = (self.pos[0] + dx * self.alpha, self.pos[1] + dy * self.alpha)
        return self.pos


# ----------------------------
# Entities / FX
# ----------------------------

class Particle:
    def __init__(self, x: float, y: float, vx: float, vy: float, life: float, color: Tuple[int, int, int], size: float):
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy
        self.life = life
        self.max_life = life
        self.color = color
        self.size = size

    def update(self, dt: float):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vx *= (0.98 ** (dt * 60))
        self.vy *= (0.98 ** (dt * 60))
        self.life -= dt

    def draw(self, surf: pygame.Surface):
        if self.life <= 0:
            return
        t = self.life / self.max_life
        a = int(190 * t)
        r = max(1, int(self.size * (0.7 + 0.6 * (1 - t))))
        col = (self.color[0], self.color[1], self.color[2], a)
        pygame.draw.circle(surf, col, (int(self.x), int(self.y)), r)


class Entity:
    def __init__(self, x: float, y: float, r: float):
        self.x, self.y, self.r = x, y, r
        self.vx, self.vy = 0.0, 0.0
        self.alive = True

    def update(self, dt: float):
        self.x += self.vx * dt
        self.y += self.vy * dt

    def draw(self, world: pygame.Surface, glow_layer: pygame.Surface):
        raise NotImplementedError

    def collides_with(self, px: float, py: float, pr: float) -> bool:
        return length(self.x - px, self.y - py) <= (self.r + pr)


class Orb(Entity):
    def __init__(self, x: float, y: float, speed: float):
        super().__init__(x, y, r=16)
        self.vy = speed
        self.color = (90, 220, 255)
        self.glow = make_radial_glow(34, self.color, power=2.2)
        self.phase = random.random() * math.tau

    def update(self, dt: float):
        super().update(dt)
        self.phase += dt * 6.0
        self.x += math.sin(self.phase) * 24 * dt

    def draw(self, world: pygame.Surface, glow_layer: pygame.Surface):
        glow_layer.blit(self.glow, (int(self.x - 34), int(self.y - 34)), special_flags=pygame.BLEND_ADD)
        pygame.draw.circle(world, (240, 255, 255), (int(self.x), int(self.y)), 7)
        pygame.draw.circle(world, self.color, (int(self.x), int(self.y)), 14, width=2)


class Mine(Entity):
    def __init__(self, x: float, y: float, speed: float):
        super().__init__(x, y, r=18)
        self.vy = speed
        self.color = (255, 80, 160)
        self.glow = make_radial_glow(38, self.color, power=2.0)
        self.phase = random.random() * math.pi * 2

    def update(self, dt: float):
        super().update(dt)
        self.phase += dt * 6.0
        self.x += math.sin(self.phase) * 22 * dt

    def draw(self, world: pygame.Surface, glow_layer: pygame.Surface):
        glow_layer.blit(self.glow, (int(self.x - 38), int(self.y - 38)), special_flags=pygame.BLEND_ADD)
        pygame.draw.circle(world, (255, 200, 235), (int(self.x), int(self.y)), 6)
        pygame.draw.circle(world, self.color, (int(self.x), int(self.y)), 16, width=3)
        for i in range(8):
            ang = i * (math.tau / 8)
            x2 = self.x + math.cos(ang) * 22
            y2 = self.y + math.sin(ang) * 22
            pygame.draw.line(world, (255, 130, 200), (int(self.x), int(self.y)), (int(x2), int(y2)), 2)


class Comet(Entity):
    def __init__(self, x: float, y: float, speed: float):
        super().__init__(x, y, r=20)
        self.vy = speed
        self.vx = random.choice([-1, 1]) * random.uniform(70, 140)
        self.color = (255, 210, 80)
        self.glow = make_radial_glow(44, self.color, power=2.4)
        self.tail: List[Tuple[float, float]] = []

    def update(self, dt: float):
        super().update(dt)
        self.tail.append((self.x, self.y))
        if len(self.tail) > 14:
            self.tail.pop(0)

    def draw(self, world: pygame.Surface, glow_layer: pygame.Surface):
        for i, (tx, ty) in enumerate(self.tail):
            t = i / max(1, (len(self.tail) - 1))
            a = int(30 + 120 * t)
            pygame.draw.circle(glow_layer, (255, 220, 120, a), (int(tx), int(ty)), int(6 + 16 * t))

        glow_layer.blit(self.glow, (int(self.x - 44), int(self.y - 44)), special_flags=pygame.BLEND_ADD)
        pygame.draw.circle(world, (255, 255, 240), (int(self.x), int(self.y)), 10)
        pygame.draw.circle(world, self.color, (int(self.x), int(self.y)), 18, width=3)


class Alien(Entity):
    def __init__(self, x: float, y: float, speed: float):
        super().__init__(x, y, r=20)
        self.vy = speed * 0.85
        self.vx = random.uniform(-90, 90)
        self.color = (120, 255, 170)
        self.glow = make_radial_glow(46, self.color, power=2.1)
        self.wob = random.random() * math.tau
        self.blink = random.random() * math.tau

    def update(self, dt: float):
        super().update(dt)
        self.wob += dt * 3.2
        self.blink += dt * 6.8
        self.x += math.sin(self.wob) * 42 * dt

        if self.x < 60:
            self.x = 60
            self.vx *= -0.7
        if self.x > 1220:
            self.x = 1220
            self.vx *= -0.7

    def draw(self, world: pygame.Surface, glow_layer: pygame.Surface):
        glow_layer.blit(self.glow, (int(self.x - 46), int(self.y - 46)), special_flags=pygame.BLEND_ADD)

        pygame.draw.ellipse(world, (40, 70, 65), (int(self.x - 18), int(self.y - 14), 36, 28))
        pygame.draw.ellipse(world, self.color, (int(self.x - 18), int(self.y - 14), 36, 28), 2)

        blink = 0.25 + 0.75 * (0.5 + 0.5 * math.sin(self.blink))
        eye_h = max(2, int(8 * blink))
        pygame.draw.ellipse(world, (10, 10, 10), (int(self.x - 10), int(self.y - 4), 8, eye_h))
        pygame.draw.ellipse(world, (10, 10, 10), (int(self.x + 2), int(self.y - 4), 8, eye_h))

        pygame.draw.line(world, (180, 255, 210), (int(self.x - 10), int(self.y - 14)), (int(self.x - 16), int(self.y - 24)), 2)
        pygame.draw.line(world, (180, 255, 210), (int(self.x + 10), int(self.y - 14)), (int(self.x + 16), int(self.y - 24)), 2)
        pygame.draw.circle(world, (255, 255, 255), (int(self.x - 16), int(self.y - 24)), 3)
        pygame.draw.circle(world, (255, 255, 255), (int(self.x + 16), int(self.y - 24)), 3)


class Player:
    def __init__(self, x: float, y: float):
        self.x, self.y = x, y
        self.r = 24
        self.color = (155, 130, 255)
        self.glow = make_radial_glow(68, self.color, power=2.0)
        self.trail: List[Tuple[float, float]] = []
        self.ufo_phase = 0.0

    def update(self, dt: float, target: Tuple[float, float]):
        tx, ty = target
        self.x = lerp(self.x, tx, clamp(dt * 12, 0.0, 1.0))
        self.y = lerp(self.y, ty, clamp(dt * 12, 0.0, 1.0))
        self.ufo_phase += dt * 3.5

        self.trail.append((self.x, self.y))
        if len(self.trail) > 22:
            self.trail.pop(0)

    def draw(self, world: pygame.Surface, glow_layer: pygame.Surface, shield: float = 0.0, magnet: float = 0.0):
        for i, (px, py) in enumerate(self.trail):
            t = i / max(1, (len(self.trail) - 1))
            a = int(30 + 130 * t)
            col = (self.color[0], self.color[1], self.color[2], a)
            pygame.draw.circle(glow_layer, col, (int(px), int(py)), int(10 + 22 * t))

        glow_layer.blit(self.glow, (int(self.x - 68), int(self.y - 68)), special_flags=pygame.BLEND_ADD)

        bob = math.sin(self.ufo_phase) * 3.0
        cx, cy = self.x, self.y + bob

        pygame.draw.ellipse(world, (220, 220, 245), (int(cx - 28), int(cy - 10), 56, 22))
        pygame.draw.ellipse(world, self.color, (int(cx - 28), int(cy - 10), 56, 22), 2)

        pygame.draw.ellipse(world, (210, 255, 250), (int(cx - 16), int(cy - 28), 32, 22))
        pygame.draw.ellipse(world, (120, 170, 255), (int(cx - 16), int(cy - 28), 32, 22), 2)

        for i in range(5):
            lx = cx - 18 + i * 9
            ly = cy + 2
            tw = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(self.ufo_phase * 2 + i))
            col = (255, int(180 + 60 * tw), int(210 + 40 * tw))
            pygame.draw.circle(world, col, (int(lx), int(ly)), 3)

        if shield > 0:
            a = int(80 + 120 * min(1.0, shield / 2.0))
            pygame.draw.circle(glow_layer, (120, 255, 190, a), (int(cx), int(cy)), 44, 4)
            pygame.draw.circle(glow_layer, (80, 220, 255, int(a * 0.6)), (int(cx), int(cy)), 52, 2)

        if magnet > 0:
            a = int(50 + 90 * min(1.0, magnet / 2.0))
            pygame.draw.circle(glow_layer, (255, 220, 120, a), (int(cx), int(cy)), 88, 2)


# ----------------------------
# Systems
# ----------------------------

class Spawner:
    def __init__(self, cfg: GameConfig):
        self.cfg = cfg
        self.orb_acc = 0.0
        self.mine_acc = 0.0
        self.comet_acc = 0.0
        self.alien_acc = 0.0

    def update(self, dt: float, entities: List[Entity], difficulty: float):
        self.orb_acc += dt * (self.cfg.spawn_orb_per_s * difficulty)
        self.mine_acc += dt * (self.cfg.spawn_mine_per_s * difficulty)
        self.comet_acc += dt * (self.cfg.spawn_comet_per_s * (0.8 + 0.2 * difficulty))
        self.alien_acc += dt * (self.cfg.spawn_alien_per_s * (0.9 + 0.15 * difficulty))

        while self.orb_acc >= 1.0:
            self.orb_acc -= 1.0
            entities.append(self._spawn_orb(difficulty))
        while self.mine_acc >= 1.0:
            self.mine_acc -= 1.0
            entities.append(self._spawn_mine(difficulty))
        while self.comet_acc >= 1.0:
            self.comet_acc -= 1.0
            entities.append(self._spawn_comet(difficulty))
        while self.alien_acc >= 1.0:
            self.alien_acc -= 1.0
            entities.append(self._spawn_alien(difficulty))

    def _spawn_orb(self, difficulty: float) -> Orb:
        x = random.uniform(60, self.cfg.width - 60)
        speed = (self.cfg.base_fall_speed * difficulty) + random.uniform(0, self.cfg.fall_speed_variation)
        return Orb(x, -30, speed)

    def _spawn_mine(self, difficulty: float) -> Mine:
        x = random.uniform(60, self.cfg.width - 60)
        speed = (self.cfg.base_fall_speed * 0.85 * difficulty) + random.uniform(0, self.cfg.fall_speed_variation * 0.85)
        return Mine(x, -40, speed)

    def _spawn_comet(self, difficulty: float) -> Comet:
        x = random.uniform(80, self.cfg.width - 80)
        speed = (self.cfg.base_fall_speed * difficulty) + random.uniform(160, 320)
        return Comet(x, -60, speed)

    def _spawn_alien(self, difficulty: float) -> Alien:
        x = random.uniform(80, self.cfg.width - 80)
        speed = (self.cfg.base_fall_speed * 0.95 * difficulty) + random.uniform(80, 180)
        return Alien(x, -60, speed)


class HUD:
    def __init__(self):
        self.font_big = pygame.font.SysFont("poppins", 28, bold=True)
        self.font = pygame.font.SysFont("poppins", 18, bold=False)
        self.small = pygame.font.SysFont("poppins", 14)

    def draw(self, screen: pygame.Surface, score: int, lives: int, combo: int,
             hand_ok: bool, fps: float, shield: float, magnet: float, difficulty: float):
        s = self.font_big.render(f"SCORE  {score}", True, (240, 245, 255))
        screen.blit(s, (18, 14))

        l = self.font.render(f"VIDAS: {lives}", True, (200, 220, 255))
        screen.blit(l, (18, 50))

        c = self.font.render(f"COMBO: x{max(1, combo)}", True, (255, 210, 120))
        screen.blit(c, (18, 76))

        if shield > 0:
            sh = self.small.render(f"ESCUDO: {shield:0.1f}s", True, (120, 255, 190))
            screen.blit(sh, (18, 104))
        if magnet > 0:
            mg = self.small.render(f"IMÁN: {magnet:0.1f}s", True, (255, 220, 120))
            screen.blit(mg, (18, 120))

        hs = "MANO: OK" if hand_ok else "MANO: NO DETECTADA (usa mouse)"
        col = (120, 255, 170) if hand_ok else (255, 170, 170)
        screen.blit(self.small.render(hs, True, col), (18, 140))

        f = self.small.render(f"FPS: {fps:.0f}   Dificultad: x{difficulty:.2f}", True, (180, 200, 240))
        screen.blit(f, (18, 158))


# ----------------------------
# Game
# ----------------------------

class Game:
    def __init__(self, cfg: GameConfig):
        self.cfg = cfg

        pygame.init()
        pygame.display.set_caption("Alien Nebula Catch — Hand Control (MediaPipe + Pygame)")
        self.screen = pygame.display.set_mode((cfg.width, cfg.height))
        self.clock = pygame.time.Clock()

        self.world = pygame.Surface((cfg.width, cfg.height))
        self.glow_layer = pygame.Surface((cfg.width, cfg.height), pygame.SRCALPHA)

        self.starfield = Starfield(cfg.width, cfg.height)

        self.tracker = HandTracker(cfg)
        self.smoother = PointerSmoother(cfg.smooth_alpha, cfg.hand_deadzone)

        self.spawner = Spawner(cfg)
        self.hud = HUD()

        self.reset()

        self.show_cam_inset = True
        self.use_mouse_fallback = True

    def reset(self):
        self.score = 0
        self.lives = self.cfg.start_lives
        self.combo = 0
        self.game_over = False

        self.entities: List[Entity] = []
        self.particles: List[Particle] = []

        self.player = Player(self.cfg.width * 0.5, self.cfg.height * 0.78)

        self.slowmo_timer = 0.0
        self.last_hit_time = 0.0

        self.shield_timer = 0.0
        self.magnet_timer = 0.0

        self.shake_timer = 0.0
        self.shake_strength = 0.0
        self.start_time = time.time()

        self.last_target = (self.player.x, self.player.y)

    def run(self):
        try:
            while True:
                dt = self.clock.tick(self.cfg.fps) / 1000.0
                fps = self.clock.get_fps()
                self._handle_events()
                self._update(dt)
                self._draw(fps)
        finally:
            self.tracker.close()
            pygame.quit()

    def _handle_events(self):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                raise SystemExit
            if ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    raise SystemExit
                if ev.key == pygame.K_r:
                    self.reset()
                if ev.key == pygame.K_v:
                    self.show_cam_inset = not self.show_cam_inset
                if ev.key == pygame.K_m:
                    self.use_mouse_fallback = not self.use_mouse_fallback

    def _difficulty(self) -> float:
        mins = (time.time() - self.start_time) / 60.0
        ramp = 1.0 + mins * self.cfg.difficulty_ramp_per_min
        score_boost = 1.0 + min(0.8, self.score / 2500.0) * 0.35
        return clamp(ramp * score_boost, 1.0, 2.6)

    def _update(self, dt: float):
        self.starfield.update(dt)

        if self.slowmo_timer > 0:
            self.slowmo_timer -= dt
            dt_game = dt * 0.55
        else:
            dt_game = dt

        if self.shield_timer > 0:
            self.shield_timer -= dt_game
        if self.magnet_timer > 0:
            self.magnet_timer -= dt_game
        if self.shake_timer > 0:
            self.shake_timer -= dt_game

        hand_pos = self.tracker.update()
        smooth = self.smoother.update(hand_pos)
        hand_ok = smooth is not None and (hand_pos is not None)

        if smooth is not None:
            tx = smooth[0] * self.cfg.width
            ty = smooth[1] * self.cfg.height
        else:
            tx, ty = self.player.x, self.player.y

        if (not hand_ok) and self.use_mouse_fallback:
            mx, my = pygame.mouse.get_pos()
            tx, ty = mx, my

        tx = clamp(tx, 40, self.cfg.width - 40)
        ty = clamp(ty, 60, self.cfg.height - 40)
        self.last_target = (tx, ty)

        if not self.game_over:
            self.player.update(dt_game, (tx, ty))

            difficulty = self._difficulty()
            self.spawner.update(dt_game, self.entities, difficulty)

            for e in self.entities:
                e.update(dt_game)
                if e.y > self.cfg.height + 140:
                    e.alive = False

            if self.magnet_timer > 0:
                px, py = self.player.x, self.player.y
                for e in self.entities:
                    if not e.alive:
                        continue
                    if isinstance(e, Orb):
                        dx = px - e.x
                        dy = py - e.y
                        d = length(dx, dy)
                        if d < self.cfg.magnet_radius_px and d > 1e-3:
                            pull = self.cfg.magnet_pull * (1.0 - d / self.cfg.magnet_radius_px)
                            e.vx += (dx / d) * pull * dt_game
                            e.vy += (dy / d) * pull * dt_game

            self._collisions()
            self.entities = [e for e in self.entities if e.alive]

        for p in self.particles:
            p.update(dt_game)
        self.particles = [p for p in self.particles if p.life > 0]

        if self.lives <= 0:
            self.game_over = True

    def _do_shake(self, strength: float, duration: float):
        self.shake_strength = max(self.shake_strength, strength)
        self.shake_timer = max(self.shake_timer, duration)

    def _collisions(self):
        px, py, pr = self.player.x, self.player.y, self.player.r

        for e in self.entities:
            if not e.alive:
                continue

            if e.collides_with(px, py, pr):
                if isinstance(e, Orb):
                    e.alive = False
                    self.score += self.cfg.orb_score * max(1, self.combo)
                    self.combo = min(8, self.combo + 1)
                    self._burst(e.x, e.y, (90, 220, 255), count=22)

                elif isinstance(e, Comet):
                    e.alive = False
                    self.score += self.cfg.comet_score * max(1, self.combo)
                    self.combo = min(10, self.combo + 2)
                    self.slowmo_timer = 2.2
                    self._burst(e.x, e.y, (255, 210, 80), count=40)

                elif isinstance(e, Alien):
                    e.alive = False
                    self.score += self.cfg.alien_score * max(1, self.combo)
                    self.combo = min(10, self.combo + 2)
                    self.shield_timer = self.cfg.shield_duration_s
                    self.magnet_timer = self.cfg.magnet_duration_s
                    self._burst(e.x, e.y, (120, 255, 170), count=44)

                elif isinstance(e, Mine):
                    e.alive = False
                    if self.shield_timer > 0:
                        self.shield_timer = 0.0
                        self.combo = max(0, self.combo - 1)
                        self._burst(e.x, e.y, (120, 255, 190), count=55)
                        self._do_shake(6.0, 0.18)
                    else:
                        self.lives -= self.cfg.mine_damage
                        self.combo = 0
                        self.last_hit_time = time.time()
                        self._burst(e.x, e.y, (255, 80, 160), count=55)
                        self._do_shake(10.0, 0.25)

    def _burst(self, x: float, y: float, color: Tuple[int, int, int], count: int = 20):
        for _ in range(count):
            ang = random.random() * math.tau
            spd = random.uniform(80, 440)
            vx = math.cos(ang) * spd
            vy = math.sin(ang) * spd
            life = random.uniform(0.25, 0.85)
            size = random.uniform(2.5, 6.5)
            self.particles.append(Particle(x, y, vx, vy, life, color, size))

    def _draw_cam_inset(self):
        if not self.show_cam_inset:
            return
        if self.tracker.debug_frame_small is None:
            return

        frame = self.tracker.debug_frame_small  # BGR 360x270

        # ✅ FIX REAL: convertir a surface SIN rotar (swapaxes, no rot90)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))  # (W,H,3) sin rotación

        inset = pygame.Surface((378, 288), pygame.SRCALPHA)
        pygame.draw.rect(inset, (0, 0, 0, 140), (0, 0, 378, 288), border_radius=16)
        pygame.draw.rect(inset, (255, 255, 255, 70), (0, 0, 378, 288), width=2, border_radius=16)
        inset.blit(surf, (9, 9))

        # Landmarks y conexiones: ahora coinciden 1:1 con el video (ya no quedan al revés)
        if self.tracker.debug_landmarks and self.tracker.debug_connections:
            pts = self.tracker.debug_landmarks

            for a, b in self.tracker.debug_connections:
                ax, ay = pts[a]
                bx, by = pts[b]
                pygame.draw.line(inset, (120, 255, 170, 180), (9 + ax, 9 + ay), (9 + bx, 9 + by), 3)

            for i, (x, y) in enumerate(pts):
                if i == 8:
                    pygame.draw.circle(inset, (255, 255, 255, 230), (9 + x, 9 + y), 8)
                    pygame.draw.circle(inset, (90, 220, 255, 220), (9 + x, 9 + y), 6)
                else:
                    pygame.draw.circle(inset, (255, 255, 255, 170), (9 + x, 9 + y), 4)

        self.screen.blit(inset, (self.cfg.width - 398, 16))

    def _draw(self, fps: float):
        ox, oy = 0, 0
        if self.shake_timer > 0:
            k = self.shake_strength
            ox = int(random.uniform(-k, k))
            oy = int(random.uniform(-k, k))

        self.world.fill((0, 0, 0))
        self.starfield.draw(self.world)
        self.glow_layer.fill((0, 0, 0, 0))

        for e in self.entities:
            e.draw(self.world, self.glow_layer)

        self.player.draw(self.world, self.glow_layer, shield=self.shield_timer, magnet=self.magnet_timer)

        for p in self.particles:
            p.draw(self.glow_layer)

        if self.cfg.show_crosshair and (not self.game_over):
            tx, ty = self.last_target
            pygame.draw.circle(self.glow_layer, (90, 220, 255, 110), (int(tx), int(ty)), 22, 2)
            pygame.draw.circle(self.glow_layer, (120, 255, 170, 70), (int(tx), int(ty)), 36, 1)

        self.screen.blit(self.world, (ox, oy))
        self.screen.blit(self.glow_layer, (ox, oy), special_flags=pygame.BLEND_ADD)

        vign = pygame.Surface((self.cfg.width, self.cfg.height), pygame.SRCALPHA)
        pygame.draw.rect(vign, (0, 0, 0, 70), (0, 0, self.cfg.width, self.cfg.height), width=80)
        self.screen.blit(vign, (0, 0))

        if time.time() - self.last_hit_time < 0.22:
            flash = pygame.Surface((self.cfg.width, self.cfg.height), pygame.SRCALPHA)
            flash.fill((255, 80, 160, 40))
            self.screen.blit(flash, (0, 0))

        hand_ok = self.tracker.last_pos is not None and (time.time() - self.tracker.last_seen_time) <= self.cfg.lost_hand_timeout_s
        self.hud.draw(
            self.screen,
            self.score,
            self.lives,
            self.combo,
            hand_ok,
            fps,
            max(0.0, self.shield_timer),
            max(0.0, self.magnet_timer),
            self._difficulty(),
        )

        if self.game_over:
            overlay = pygame.Surface((self.cfg.width, self.cfg.height), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 150))
            self.screen.blit(overlay, (0, 0))
            font = pygame.font.SysFont("poppins", 54, bold=True)
            t = font.render("GAME OVER", True, (255, 230, 240))
            self.screen.blit(t, (self.cfg.width // 2 - t.get_width() // 2, self.cfg.height // 2 - 90))
            font2 = pygame.font.SysFont("poppins", 20)
            t2 = font2.render("Presiona R para reiniciar — ESC para salir", True, (230, 240, 255))
            self.screen.blit(t2, (self.cfg.width // 2 - t2.get_width() // 2, self.cfg.height // 2 - 14))

        self._draw_cam_inset()
        pygame.display.flip()


def main():
    cfg = GameConfig(
        width=1280,
        height=720,
        fps=60,
        camera_index=0,
        detection_every_n_frames=1,
        smooth_alpha=0.24,
        hand_deadzone=0.01
    )
    Game(cfg).run()


if __name__ == "__main__":
    main()
