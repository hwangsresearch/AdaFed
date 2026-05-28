"""
Pygame display — 7-car chase camera grid with per-cell HUD.

Shows ALL model agents simultaneously in a 4x2 grid.
Each cell: third-person chase camera + model name / speed / status overlay.
8th cell: server info panel.  Tab highlights a car, ESC quits.
"""

import numpy as np
import pygame

from hete_fl.models.base_agent import TrafficLightState


# ── Colours ───────────────────────────────────────────────────────
BLACK   = (0, 0, 0)
WHITE   = (255, 255, 255)
DARK    = (25, 25, 30)
GREEN   = (80, 200, 80)
RED     = (220, 60, 60)
YELLOW  = (220, 200, 50)
CYAN    = (80, 200, 220)
ORANGE  = (230, 150, 50)
DIM     = (130, 130, 140)
ACCENT  = (100, 140, 255)
BAR_BG  = (50, 50, 60)
BAR_THR = (100, 180, 255)
BAR_BRK = (220, 80, 80)
BAR_STR = (220, 200, 80)

BORDER_SELECTED = ACCENT
BORDER_NORMAL   = (60, 60, 70)

_STATUS = {
    TrafficLightState.RED:    ("STOP",   RED),
    TrafficLightState.GREEN:  ("GREEN",  GREEN),
    TrafficLightState.YELLOW: ("SLOW",   YELLOW),
    TrafficLightState.NONE:   ("CRUISE", GREEN),
}


class SimulationDisplay:
    """4x2 grid showing all model agents' chase cameras."""

    # Grid: 4 columns, 2 rows
    COLS = 4
    ROWS = 2
    GAP  = 2  # pixel gap between cells

    def __init__(self, width: int = 1280, height: int = 720):
        pygame.init()
        self.width = width
        self.height = height
        self.display = pygame.display.set_mode(
            (width, height), pygame.HWSURFACE | pygame.DOUBLEBUF,
        )
        pygame.display.set_caption("Heterogeneous Autonomous Vehicle FL")
        self.clock = pygame.time.Clock()
        self.current_idx = 0

        # Cell dimensions
        self.cell_w = (width - (self.COLS - 1) * self.GAP) // self.COLS
        self.cell_h = (height - (self.ROWS - 1) * self.GAP) // self.ROWS

        # Fonts
        mono = pygame.font.match_font("consolas", bold=False)
        mono_b = pygame.font.match_font("consolas", bold=True)
        self.font_sm = pygame.font.Font(mono, 13)
        self.font_md = pygame.font.Font(mono_b, 15)
        self.font_lg = pygame.font.Font(mono_b, 18)
        self.font_title = pygame.font.Font(mono_b, 22)

        self._tick_count = 0

    # ── public API ────────────────────────────────────────────────

    def render(self, agent_infos: list[dict], server_info: dict):
        """
        Render one frame with all agents in a grid.

        agent_infos[i] keys:
            name, speed, tl_state, is_junction, plate,
            front_image, chase_image,
            vehicle_bp, location, heading, control
        """
        self._tick_count += 1
        self.display.fill(DARK)

        n = len(agent_infos)
        if n == 0:
            pygame.display.flip()
            return

        sel = self.current_idx % n

        # Draw each agent in its grid cell
        for i, info in enumerate(agent_infos):
            row, col = divmod(i, self.COLS)
            cx = col * (self.cell_w + self.GAP)
            cy = row * (self.cell_h + self.GAP)
            self._draw_agent_cell(cx, cy, info, selected=(i == sel))

        # 8th cell (bottom-right): server info
        if n < self.COLS * self.ROWS:
            row, col = divmod(n, self.COLS)
            cx = col * (self.cell_w + self.GAP)
            cy = row * (self.cell_h + self.GAP)
            self._draw_server_cell(cx, cy, server_info, agent_infos, sel)

        # Key hints bar
        self._draw_key_hints()

        pygame.display.flip()

    def tick(self, fps: int = 20) -> bool:
        """Process events, tick clock. Returns False on quit."""
        self.clock.tick(fps)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_TAB:
                    mods = pygame.key.get_mods()
                    if mods & pygame.KMOD_SHIFT:
                        self.current_idx -= 1
                    else:
                        self.current_idx += 1
        return True

    def quit(self):
        pygame.quit()

    # ── per-agent cell ────────────────────────────────────────────

    def _draw_agent_cell(self, x, y, info, selected=False):
        w, h = self.cell_w, self.cell_h

        # ── 1. Chase camera image (aspect-ratio preserved) ───────
        chase = info.get("chase_image")
        # Image fills cell width, height is proportional (16:9 → ~180px)
        img_h = int(w * 9 / 16)  # 320 * 9/16 = 180
        hud_h = h - img_h         # remaining space for HUD below

        if chase is not None:
            try:
                surf = pygame.surfarray.make_surface(chase.swapaxes(0, 1))
                surf = pygame.transform.scale(surf, (w, img_h))
                self.display.blit(surf, (x, y))
            except Exception:
                pygame.draw.rect(self.display, DARK, (x, y, w, img_h))
        else:
            pygame.draw.rect(self.display, DARK, (x, y, w, img_h))
            self._text_center("No Camera", x + w // 2, y + img_h // 2,
                              self.font_md, DIM)

        # Model name overlay on image (top-left)
        name = info.get("name", "???")
        plate = info.get("plate", "")
        self._draw_overlay_bar(x, y, w, 22)
        self._text(f" {name}", x + 4, y + 3, self.font_md, WHITE)
        plate_surf = self.font_sm.render(f"[{plate}]", True, YELLOW)
        self.display.blit(plate_surf,
                          (x + w - plate_surf.get_width() - 6, y + 5))

        # ── 2. HUD panel below image ────────────────────────────
        hud_y = y + img_h
        pygame.draw.rect(self.display, (20, 20, 25), (x, hud_y, w, hud_h))

        speed = info.get("speed", 0.0)
        tl = info.get("tl_state", TrafficLightState.NONE)
        is_junc = info.get("is_junction", False)

        # Status
        if tl == TrafficLightState.RED:
            status, status_col = "STOP", RED
        elif is_junc:
            status, status_col = "JUNC", ORANGE
        else:
            status, status_col = "CRUISE", GREEN

        # Row 1: speed (left) + status (right)
        yc = hud_y + 6
        spd_col = GREEN if speed > 5 else RED if speed < 0.5 else YELLOW
        self._text(f"{speed:4.1f} km/h", x + 8, yc, self.font_lg, spd_col)

        st_surf = self.font_md.render(status, True, status_col)
        self.display.blit(st_surf,
                          (x + w - st_surf.get_width() - 10, yc + 2))
        # TL dot
        tl_col = _STATUS.get(tl, ("", DIM))[1]
        pygame.draw.circle(self.display, tl_col,
                           (x + w - st_surf.get_width() - 22, yc + 10), 5)

        # Row 2: vehicle bp + heading
        yc += 24
        bp = info.get("vehicle_bp", "")
        heading = info.get("heading", 0.0)
        compass = self._heading_to_compass(heading)
        self._text(f"{bp}", x + 8, yc, self.font_sm, DIM)
        self._text(f"{compass}", x + w - 28, yc, self.font_sm, WHITE)

        # Row 3: location
        yc += 16
        loc = info.get("location")
        if loc:
            self._text(f"({loc[0]:5.0f},{loc[1]:5.0f})",
                       x + 8, yc, self.font_sm, DIM)

        # Row 4-6: Control bars
        ctrl = info.get("control")
        if ctrl:
            yc += 18
            bar_w = w - 28
            bar_h = 10
            bx = x + 20

            # Throttle
            self._text("T", x + 8, yc - 1, self.font_sm, DIM)
            self._draw_bar(bx, yc, bar_w, bar_h,
                           ctrl.get("throttle", 0), BAR_THR)
            yc += 14

            # Steer
            self._text("S", x + 8, yc - 1, self.font_sm, DIM)
            self._draw_steer_bar(bx, yc, bar_w, bar_h,
                                 ctrl.get("steer", 0))
            yc += 14

            # Brake
            self._text("B", x + 8, yc - 1, self.font_sm, DIM)
            self._draw_bar(bx, yc, bar_w, bar_h,
                           ctrl.get("brake", 0), BAR_BRK)

        # ── 3. Border ───────────────────────────────────────────
        border_col = BORDER_SELECTED if selected else BORDER_NORMAL
        bw = 3 if selected else 1
        pygame.draw.rect(self.display, border_col, (x, y, w, h), bw)

    # ── server info cell (8th slot) ───────────────────────────────

    def _draw_server_cell(self, x, y, server_info, agent_infos, sel_idx):
        w, h = self.cell_w, self.cell_h
        pygame.draw.rect(self.display, DARK, (x, y, w, h))
        pygame.draw.rect(self.display, BORDER_NORMAL, (x, y, w, h), 1)

        yc = y + 10

        # Title
        self._text("HETE-FL", x + 8, yc, self.font_title, ACCENT)
        yc += 28

        # Server stats
        fps = server_info.get("fps", 0)
        nv = server_info.get("num_vehicles", 0)
        nw = server_info.get("num_walkers", 0)
        sim_secs = self._tick_count // 20
        sim_time = f"{sim_secs // 60:02d}:{sim_secs % 60:02d}"

        self._text(f"FPS: {fps:.0f}", x + 8, yc, self.font_md, WHITE)
        yc += 20
        self._text(f"Time: {sim_time}", x + 8, yc, self.font_sm, DIM)
        yc += 18
        self._text(f"Vehicles: {nv}", x + 8, yc, self.font_sm, CYAN)
        yc += 16
        self._text(f"Walkers:  {nw}", x + 8, yc, self.font_sm, CYAN)
        yc += 24

        # Divider
        pygame.draw.line(self.display, DIM,
                         (x + 8, yc), (x + w - 8, yc), 1)
        yc += 10

        # Selected agent detail
        n = len(agent_infos)
        if n > 0:
            sel = agent_infos[sel_idx % n]
            name = sel.get("name", "???")
            bp = sel.get("vehicle_bp", "")
            speed = sel.get("speed", 0.0)
            loc = sel.get("location")
            heading = sel.get("heading", 0.0)

            self._text(f"Selected:", x + 8, yc, self.font_sm, DIM)
            yc += 16
            self._text(f" {name}", x + 8, yc, self.font_md, ACCENT)
            yc += 20
            if bp:
                self._text(f" {bp}", x + 8, yc, self.font_sm, DIM)
                yc += 16
            spd_col = GREEN if speed > 5 else RED if speed < 0.5 else YELLOW
            self._text(f" {speed:5.1f} km/h", x + 8, yc,
                       self.font_md, spd_col)
            yc += 20
            compass = self._heading_to_compass(heading)
            self._text(f" {heading:5.1f} {compass}", x + 8, yc,
                       self.font_sm, WHITE)
            yc += 16
            if loc:
                self._text(f" ({loc[0]:5.0f}, {loc[1]:5.0f})",
                           x + 8, yc, self.font_sm, WHITE)

    # ── key hints ─────────────────────────────────────────────────

    def _draw_key_hints(self):
        hint = "[Tab] Select   [ESC] Quit"
        surf = self.font_sm.render(hint, True, DIM)
        x = (self.width - surf.get_width()) // 2
        y = self.height - 20
        bg = pygame.Surface((surf.get_width() + 12, surf.get_height() + 4))
        bg.fill(BLACK)
        bg.set_alpha(140)
        self.display.blit(bg, (x - 6, y - 2))
        self.display.blit(surf, (x, y))

    # ── drawing helpers ───────────────────────────────────────────

    def _draw_overlay_bar(self, x, y, w, h):
        bar = pygame.Surface((w, h))
        bar.fill(BLACK)
        bar.set_alpha(160)
        self.display.blit(bar, (x, y))

    def _draw_bar(self, x, y, w, h, value, colour):
        pygame.draw.rect(self.display, BAR_BG, (x, y, w, h), border_radius=2)
        fill = max(0, min(int(w * abs(value)), w))
        if fill > 0:
            pygame.draw.rect(self.display, colour,
                             (x, y, fill, h), border_radius=2)

    def _draw_steer_bar(self, x, y, w, h, value):
        pygame.draw.rect(self.display, BAR_BG, (x, y, w, h), border_radius=2)
        mid = x + w // 2
        pygame.draw.line(self.display, DIM, (mid, y), (mid, y + h), 1)
        fill = int((w // 2) * abs(value))
        if value > 0:
            pygame.draw.rect(self.display, BAR_STR,
                             (mid, y, fill, h), border_radius=2)
        elif value < 0:
            pygame.draw.rect(self.display, BAR_STR,
                             (mid - fill, y, fill, h), border_radius=2)

    def _text(self, text: str, x: int, y: int, font, colour):
        surf = font.render(text, True, colour)
        self.display.blit(surf, (x, y))

    def _text_center(self, text: str, cx: int, cy: int, font, colour):
        surf = font.render(text, True, colour)
        self.display.blit(surf, (cx - surf.get_width() // 2,
                                  cy - surf.get_height() // 2))

    @staticmethod
    def _heading_to_compass(yaw: float) -> str:
        dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        idx = int(((yaw + 360 + 22.5) % 360) / 45)
        return dirs[idx % 8]
