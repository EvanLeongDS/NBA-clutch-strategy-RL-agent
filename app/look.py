"""How the dashboard looks: team colors and logos, player photos, and the HTML pieces the pages share (the
scorebug, option bars, the five on the floor, scoreboard tiles and the play-by-play).

Logos and photos load in the browser from ESPN's and the NBA's image servers; a photo that does not load
leaves the player's initials. Colors are each team's own (ESPN's), darkened where they would be too light to
read on white, and two teams on one graphic are kept apart when their colors are alike.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass

LOGO = "https://a.espncdn.com/combiner/i?img=/i/teamlogos/nba/500/{}.png&h=96&w=96"
LEAGUE_LOGO = "https://a.espncdn.com/combiner/i?img=/i/teamlogos/leagues/500/nba.png&h=96&w=96"
NBA_PHOTO = "https://cdn.nba.com/headshots/nba/latest/260x190/{}.png"           # a silhouette if unknown
ESPN_PHOTO = "https://a.espncdn.com/combiner/i?img=/i/headshots/nba/players/full/{}.png&w=140&h=102&scale=crop"
GRAY, LIGHT, WHITE, INK = "#8a919c", "#d5d9df", "#ffffff", "#101828"
APART = 110                      # colors closer than this (redmean distance) are too alike to tell apart

#           NBA id: (key, ESPN code, nickname, color, second color)
TEAMS = {
    1610612737: ("atl", "atl", "Hawks", "#c8102e", "#fdb927"),
    1610612738: ("bos", "bos", "Celtics", "#008348", "#ffffff"),
    1610612751: ("bkn", "bkn", "Nets", "#000000", "#ffffff"),
    1610612766: ("cha", "cha", "Hornets", "#008ca8", "#1d1060"),
    1610612741: ("chi", "chi", "Bulls", "#ce1141", "#000000"),
    1610612739: ("cle", "cle", "Cavaliers", "#860038", "#bc945c"),
    1610612742: ("dal", "dal", "Mavericks", "#0064b1", "#bbc4ca"),
    1610612743: ("den", "den", "Nuggets", "#0e2240", "#fec524"),
    1610612765: ("det", "det", "Pistons", "#1d428a", "#c8102e"),
    1610612744: ("gsw", "gs", "Warriors", "#fdb927", "#1d428a"),
    1610612745: ("hou", "hou", "Rockets", "#ce0e2d", "#000000"),
    1610612754: ("ind", "ind", "Pacers", "#0c2340", "#ffd520"),
    1610612746: ("lac", "lac", "Clippers", "#12173f", "#c8102e"),
    1610612747: ("lal", "lal", "Lakers", "#552583", "#fdb927"),
    1610612763: ("mem", "mem", "Grizzlies", "#5d76a9", "#12173f"),
    1610612748: ("mia", "mia", "Heat", "#98002e", "#000000"),
    1610612749: ("mil", "mil", "Bucks", "#00471b", "#eee1c6"),
    1610612750: ("min", "min", "Timberwolves", "#266092", "#79bc43"),
    1610612740: ("nop", "no", "Pelicans", "#0a2240", "#b4975a"),
    1610612752: ("nyk", "ny", "Knicks", "#1d428a", "#f58426"),
    1610612760: ("okc", "okc", "Thunder", "#007ac1", "#ef3b24"),
    1610612753: ("orl", "orl", "Magic", "#0150b5", "#9ca0a3"),
    1610612755: ("phi", "phi", "76ers", "#1d428a", "#e01234"),
    1610612756: ("phx", "phx", "Suns", "#29127a", "#e56020"),
    1610612757: ("por", "por", "Trail Blazers", "#e03a3e", "#000000"),
    1610612758: ("sac", "sac", "Kings", "#5a2d81", "#6a7a82"),
    1610612759: ("sas", "sa", "Spurs", "#000000", "#c4ced4"),
    1610612761: ("tor", "tor", "Raptors", "#d91244", "#000000"),
    1610612762: ("uta", "utah", "Jazz", "#4e008e", "#79a3dc"),
    1610612764: ("was", "wsh", "Wizards", "#e31837", "#002b5c"),
}


# ------------------------------------------------------------------------------- colors
def _rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def _hex(r: float, g: float, b: float) -> str:
    return "#" + "".join(f"{round(min(max(x, 0), 255)):02x}" for x in (r, g, b))


def _luminance(c: str) -> float:
    def lin(x: int) -> float:
        x /= 255
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(x) for x in _rgb(c))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str = WHITE) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def distance(a: str, b: str) -> float:
    """How different two colors look ("redmean", a cheap stand-in for a perceptual distance)."""
    (r1, g1, b1), (r2, g2, b2) = _rgb(a), _rgb(b)
    rm = (r1 + r2) / 2
    return math.sqrt((2 + rm / 256) * (r1 - r2) ** 2 + 4 * (g1 - g2) ** 2
                     + (2 + (255 - rm) / 256) * (b1 - b2) ** 2)


def mix(a: str, b: str, share_b: float) -> str:
    return _hex(*(x + (y - x) * share_b for x, y in zip(_rgb(a), _rgb(b), strict=True)))


def readable(c: str) -> str:
    """The color, darkened just enough to have 3:1 contrast on white (lines, bars, large text)."""
    for k in range(11):
        out = mix(c, "#000000", k / 20)
        if contrast(out) >= 3:
            return out
    return out


def _vivid(c: str) -> bool:
    """Not white, black or a gray: a color that says which team it is."""
    r, g, b = _rgb(c)
    return max(r, g, b) - min(r, g, b) > 40


def on(background: str) -> str:
    """Text color for a background: white or near-black, whichever reads better."""
    return WHITE if contrast(background, WHITE) >= contrast(background, INK) else INK


@dataclass(frozen=True)
class Team:
    id: int
    key: str
    espn: str
    nick: str
    color: str            # as the team uses it
    alt: str

    @property
    def abbr(self) -> str:
        return self.key.upper()

    @property
    def logo(self) -> str:
        return LOGO.format(self.espn)

    @property
    def ink(self) -> str:
        """The team's color for lines, bars and text on white: its own, or its second if the first is too
        light (the Warriors' gold), darkened if both are."""
        if contrast(self.color) >= 3:
            return self.color
        return self.alt if contrast(self.alt) >= 3 else readable(self.color)

    @property
    def second(self) -> str | None:
        """A readable second color, if the team has one that is a color at all."""
        other = self.alt if self.ink == self.color else self.color
        return readable(other) if _vivid(other) else None


_BY_ID = {i: Team(i, *v) for i, v in TEAMS.items()}
_BY_NAME = {k: t for t in _BY_ID.values() for k in (t.key, t.espn, t.nick.split()[-1].lower())}


def team(x) -> Team | None:
    """A team from its NBA id, its code (ESPN's or ours) or any form of its name ("LA Clippers", "Spurs")."""
    if x is None:
        return None
    s = str(x).strip().lower()
    if s.isdigit():
        return _BY_ID.get(int(s))
    return _BY_NAME.get(s) or (_BY_NAME.get(s.split()[-1]) if s else None)


def pair(a: Team | None, b: Team | None) -> tuple[str, str]:
    """Colors for two teams on one graphic. The second (the home team) keeps its own; the first switches to
    its second color, or to gray, when the two are alike (Knicks and Pistons, Nets and Spurs)."""
    cb = b.ink if b else GRAY
    if a is None:
        return GRAY if b else INK, cb
    for c in (a.ink, a.second, GRAY):
        if c and distance(c, cb) >= APART:
            return c, cb
    return GRAY, cb


# ------------------------------------------------------------------------------- photos
def nba_photo(person_id) -> str:
    return NBA_PHOTO.format(int(person_id))


def espn_photo(athlete_id) -> str:
    return ESPN_PHOTO.format(athlete_id)


def initials(name: str) -> str:
    parts = [p for p in name.replace(".", " ").split() if p[:1].isalpha()]
    return "".join(p[0] for p in parts[:1] + parts[1:][-1:]).upper()


def last_name(name: str) -> str:
    parts = name.split()
    if len(parts) > 2 and parts[-1].rstrip(".").lower() in ("jr", "sr", "ii", "iii", "iv"):
        return " ".join(parts[-2:])
    return parts[-1] if parts else name


# ------------------------------------------------------------------------------- pieces
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def logo(t: Team | None, cls: str = "cl-logo", text: str = "") -> str:
    """A team's logo, or a gray disc with its code (or `text`) for a side with no team."""
    if t is None:
        return f'<span class="{cls} cl-nologo">{esc(text)}</span>'
    return f'<img class="{cls}" src="{esc(t.logo)}" alt="" decoding="sync">'


def photo(url: str, name: str, cls: str = "cl-hs") -> str:
    """A head shot over the player's initials, which show if the photo does not load (or there is none)."""
    img = f'<img src="{esc(url)}" alt="" decoding="sync">' if url else ""
    return f'<span class="{cls}" data-i="{esc(initials(name))}" title="{esc(name)}">{img}</span>'


def paint(colors: dict[str, str]) -> str:
    """CSS giving keyed containers (st.container(key=...)) a team color: {key: color}."""
    return "<style>" + "".join(f".st-key-{k}{{--team:{c};--team-soft:{mix(c, WHITE, 0.9)};--team-on:{on(c)}}}"
                               for k, c in colors.items()) + "</style>"


@dataclass(frozen=True)
class Side:
    """One team on the scorebug."""
    team: Team | None
    name: str
    score: int | None = None
    ball: bool = False
    timeouts: int | None = None       # 0, 1, 2 (or more)
    to_give: int | None = None        # a foul to give: 0 or 1
    note: str = ""                    # under the name: "Home", "Away", a record


def _side(s: Side, color: str, where: str) -> str:
    pips = "" if s.timeouts is None else (
        '<span class="cl-pips" title="Timeouts left">'
        + "".join(f'<i class="{"on" if i < s.timeouts else ""}"></i>' for i in range(2)) + "</span>")
    ftg = "" if s.to_give is None else (
        f'<span class="cl-ftg {"on" if s.to_give else ""}">'
        f'{"Foul to give" if s.to_give else "No foul to give"}</span>')
    meta = f'<div class="cl-meta">{pips}{ftg}</div>' if pips or ftg else ""
    note = f" · {esc(s.note)}" if s.note else ""
    abbr = s.team.abbr if s.team else s.name[:3].upper()
    ball = f'<span class="cl-ball {"on" if s.ball else ""}" title="Has the ball"></span>'
    if s.score is None:               # no score: the ball goes by the team's code, on the side of the clock
        code = f"{ball} {esc(abbr)}" if where == "home" else f"{esc(abbr)} {ball}"
        tail = ""
    else:
        code, tail = esc(abbr), f'<div class="cl-sc"><span class="cl-score">{s.score}</span>{ball}</div>'
    return (f'<div class="cl-side {where}" style="--c:{color}">{logo(s.team, text=abbr)}'
            f'<div class="cl-id"><div class="cl-abbr">{code}</div>'
            f'<div class="cl-nick">{esc(s.name)}{note}</div>{meta}</div>{tail}</div>')


def scorebug(away: Side, home: Side, period: str, clock: str, tag: str = "", hot: bool = False,
             label: str = "", colors: tuple[str, str] | None = None) -> str:
    """The game at a glance, as on TV: both teams with logo, score, timeouts and fouls to give, the ball, and
    the period and clock between them. `tag` is a chip under the clock (always takes its room, so the bug
    keeps its height); `label` reads the whole thing out for screen readers. colors: the two teams' colors,
    if not pair()'s (which keeps the home team's)."""
    ca, ch = colors or pair(away.team, home.team)
    chip = (f'<span class="cl-tag {"hot" if hot else ""}">{esc(tag)}</span>' if tag
            else '<span class="cl-tag none">\u00a0</span>')
    return (f'<div class="cl-bug" style="--a:{ca};--h:{ch}" role="img" aria-label="{esc(label)}">'
            f'{_side(away, ca, "away")}'
            f'<div class="cl-mid"><div class="cl-per">{esc(period)}</div>'
            f'<div class="cl-clock">{esc(clock)}</div>{chip}</div>{_side(home, ch, "home")}</div>')


def banner(t: Team | None, title: str, subtitle: str = "", side: str = "") -> str:
    """A team-colored header: logo, name and a line under it; `side` (html, e.g. moment()) goes on the
    right, behind the stripe. No team: the league."""
    bg = t.color if t else "#1d2939"
    stripe = (t.second or t.ink) if t else "#c8102e"
    img = (f'<img src="{esc(t.logo if t else LEAGUE_LOGO)}" alt="" decoding="sync">')
    side = f'<div class="cl-bside">{side}</div>' if side else ""
    return (f'<div class="cl-banner{" has-side" if side else ""}" style="--bg:{bg};--fg:{on(bg)};'
            f'--stripe:{stripe}">{img}<div><div class="cl-bn">{esc(title)}</div>'
            f'<div class="cl-bs">{esc(subtitle)}</div></div>{side}</div>')


def moment(period: str, clock: str, score: str, ball: bool, note: str = "") -> str:
    """The game situation, for a banner's right side: the period and clock, the score ("Up 4") and who has
    the ball, and a note under it (fouls to give)."""
    note = f'<div class="cl-mon">{esc(note)}</div>' if note else ""
    return (f'<div class="cl-mop">{esc(period)}</div><div class="cl-moc">{esc(clock)}</div>'
            f'<div class="cl-mos">{esc(score)} <span class="cl-ball on"></span> '
            f'{"Our ball" if ball else "Their ball"}</div>{note}')


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def rates(rows: list[dict], color: str) -> str:
    """Stat tiles, one per stat: the team's value, its gap to the league average, its rank, and a strip
    placing it among the other teams (gray dots) and the average (the dark tick), the better end on the
    right. rows: {"label", "value", "avg", "others": {team: value}}, and if needed "text" (the value as
    shown), "fmt" (of the value and the average: ".1f"), "suffix" ("%"), "gap" (its format: "+.1f"), "chip"
    (text in place of the gap), "low" (lower is better) and "help" (on hovering the label)."""
    tiles = []
    for r in rows:
        v, avg, others = r["value"], r["avg"], r["others"]
        fmt, suffix, sign = r.get("fmt", ".1f"), r.get("suffix", ""), -1 if r.get("low") else 1
        lo, hi = min(*others.values(), v, avg), max(*others.values(), v, avg)

        def x(u: float, lo: float = lo, hi: float = hi, sign: int = sign) -> str:
            share = (u - lo) / ((hi - lo) or 1)
            return f"{4 + 92 * (share if sign > 0 else 1 - share):.1f}%"

        gap = format(v - avg, r.get("gap", "+.1f"))
        better = sign * float(gap)
        chip = (f'<span class="cl-rd {"up" if better > 0 else "down"}">{esc(r.get("chip", f"{gap} vs avg"))}'
                '</span>' if better else '<span class="cl-rd">even with avg</span>')
        rank = 1 + sum(sign * (u - v) > 0 for u in others.values())
        dots = "".join(f'<i style="left:{x(u)}" title="{esc(k)} {u:{fmt}}{suffix}"></i>'
                       for k, u in others.items())
        label = (f'<span title="{esc(r["help"])}">{esc(r["label"])}</span>' if r.get("help")
                 else esc(r["label"]))
        tiles.append(
            f'<div class="cl-rt"><div class="cl-rl">{label}</div>'
            f'<div class="cl-rv"><b>{esc(r.get("text", f"{v:{fmt}}{suffix}"))}</b>{chip}</div>'
            f'<div class="cl-rs">{dots}<u style="left:{x(avg)}"></u><em style="left:{x(v)}"></em></div>'
            f'<div class="cl-rk"><span>{ordinal(rank)} of {len(others) + 1}</span>'
            f'<span><u></u>avg {avg:{fmt}}{suffix}</span></div></div>')
    return f'<div class="cl-ratebox" style="--c:{color}"><div class="cl-rates">{"".join(tiles)}</div></div>'


def team_head(t: Team | None, name: str, role: str, ball: bool, color: str) -> str:
    """The top of a team's card: logo, name and whether it has the ball."""
    return (f'<div class="cl-head" style="--c:{color}">{logo(t, "cl-hlogo", name[:3].upper())}'
            f'<div><div class="cl-hname">{esc(name)}</div><div class="cl-hrole">'
            f'<span class="cl-ball {"on" if ball else "def"}"></span>{esc(role)}</div></div></div>')


def options(rows, color: str) -> str:
    """Every option with its win probability as a bar, best first: rows of (label, win, behind the best)."""
    out = []
    for i, (label, win, behind) in enumerate(rows):
        gap = f"−{100 * behind:.1f}" if round(100 * behind, 1) > 0 else ""          # no "−0.0"
        out.append(f'<div class="cl-opt {"best" if i == 0 else ""}"><span class="cl-ol">{esc(label)}</span>'
                   f'<span class="cl-ov">{100 * win:.1f}%</span><span class="cl-od">{gap}</span>'
                   f'<span class="cl-ot"><i style="width:{100 * win:.1f}%"></i></span></div>')
    return f'<div class="cl-opts" style="--c:{color}">{"".join(out)}</div>'


def floor(players: list[dict], color: str, title: str = "On the floor", preload: list[str] = ()) -> str:
    """Five players: dicts of name, photo (url), sub (a line under the name) and badges (a list). preload:
    photos to load without showing them (the bench), so that they are there when needed."""
    cells = []
    for p in players:
        badges = "".join(f'<span class="cl-badge {esc(b.split()[0].lower())}">{esc(b)}</span>'
                         for b in p.get("badges", []))
        cells.append(f'<div class="cl-pl">{photo(p["photo"], p["name"])}'
                     f'<div class="cl-pn" title="{esc(p["name"])}">{esc(last_name(p["name"]))}</div>'
                     f'<div class="cl-ps">{esc(p.get("sub", ""))}</div>'
                     f'<div class="cl-pb">{badges}</div></div>')
    hidden = "".join(f'<img src="{esc(u)}" alt="">' for u in preload)
    return (f'<div class="cl-floorbox" style="--c:{color}"><div class="cl-label">{esc(title)}</div>'
            f'<div class="cl-floor">{"".join(cells)}</div><div class="cl-pre">{hidden}</div></div>')


def lineup(players: list[dict], color: str) -> str:
    """Five players as a box score: dicts of name, photo, role ("star", "weakest FT", both or ""), status
    ("Out", "Day-To-Day" or "") and the percentages ft, three and rim (0 to 1). Each row carries its name and
    role as data attributes."""
    rows = []
    for p in players:
        badges = [b for b in ("Star", "Weakest FT") if b.lower() in p["role"].lower()]
        chips = "".join(f'<span class="cl-badge {b.split()[0].lower()}">{b}</span>' for b in badges)
        if p.get("status"):
            chips += f'<span class="cl-badge out">{esc(p["status"])}</span>'
        rows.append(f'<div class="cl-lr" data-name="{esc(p["name"])}" data-role="{esc(p["role"])}">'
                    f'{photo(p["photo"], p["name"])}'
                    f'<div class="cl-lw"><div class="cl-ln">{esc(p["name"])}</div>'
                    f'<div class="cl-lb">{chips}</div></div>'
                    + "".join(f'<span class="cl-lv">{100 * p[k]:.0f}</span>' for k in ("ft", "three", "rim"))
                    + "</div>")
    head = ('<div class="cl-lr cl-lh"><span></span><span>Player</span><span>FT%</span><span>3P%</span>'
            "<span>Rim%</span></div>")
    return f'<div class="cl-lineup" style="--c:{color}">{head}{"".join(rows)}</div>'


def tiles(games: list[tuple[Side, Side, str, str]]) -> str:
    """Scoreboard: (away, home, status, chip) per game. The chip is "Clutch", "Final" or ""."""
    out = []
    for away, home, status, chip in games:
        ca, ch = pair(away.team, home.team)
        rows = []
        for s, c in ((away, ca), (home, ch)):
            other = home if s is away else away
            lead = s.score is not None and other.score is not None and s.score > other.score
            rows.append(f'<div class="cl-trow {"lead" if lead else ""}" style="--c:{c}">'
                        f'{logo(s.team, "cl-tlogo", s.name[:3].upper())}'
                        f'<span class="cl-tname">{esc(s.name)}</span>'
                        f'<span class="cl-tsc">{"" if s.score is None else s.score}</span></div>')
        tag = f'<span class="cl-tag {"hot" if chip == "Clutch" else ""}">{esc(chip)}</span>' if chip else ""
        out.append(f'<div class="cl-tile {"hot" if chip == "Clutch" else ""}" style="--a:{ca};--h:{ch}">'
                   f'{"".join(rows)}<div class="cl-tstat"><span>{esc(status)}</span>{tag}</div></div>')
    return f'<div class="cl-tiles">{"".join(out)}</div>'


def plays(rows: list[dict]) -> str:
    """Play-by-play, newest first. Each row: team (Team or None, for the logo), clock, text, away, home (the
    score after the play), scored ("Knicks +2" or ""), color, and best: a list of (team name, advice, has the
    ball) for each team followed."""
    out = []
    for r in rows:
        best = "".join(f'<span class="cl-pa {"ball" if ball else ""}"><b>{esc(n)}</b> {esc(a)}</span>'
                       for n, a, ball in r["best"])
        scored = f'<em style="--c:{r["color"]}">{esc(r["scored"])}</em>' if r["scored"] else ""
        out.append(f'<div class="cl-pr {"scored" if r["scored"] else ""}">'
                   f'{logo(r["team"], "cl-plogo", "")}'
                   f'<div class="cl-pm"><div class="cl-pc">{esc(r["clock"])}</div>'
                   f'<div class="cl-ptext">{esc(r["text"])}</div><div class="cl-pbest">{best}</div></div>'
                   f'<div class="cl-psc"><span>{r["away"]}–{r["home"]}</span>{scored}</div></div>')
    return f'<div class="cl-pbp">{"".join(out)}</div>'


# ------------------------------------------------------------------------------- style
HEAD = "'Barlow Semi Condensed', 'Inter', system-ui, sans-serif"
CSS = """
:root{--cl-line:#e4e7ec;--cl-soft:#f5f6f8;--cl-text:#101828;--cl-muted:#5d6675;--cl-head:HEAD}
/* section titles in the ESPN manner: small, bold capitals over a rule */
[data-testid=stMain] [data-testid=stHeading] h3{font-family:var(--cl-head);font-size:1.05rem;
  font-weight:700;
  letter-spacing:.05em;text-transform:uppercase;border-bottom:1px solid var(--cl-line);padding:0 0 .45rem;
  margin-top:.6rem}
[data-testid=stMetricValue]{font-variant-numeric:tabular-nums}

/* cards: st.container(key="card_...") or "hero", colored by paint() */
[class*="st-key-card_"]{background:#fff;border:1px solid var(--cl-line);border-top:4px solid var(--team,
  #c4c9d1);
  border-radius:14px;padding:14px 16px 12px;box-shadow:0 1px 2px rgba(16,24,40,.05)}
[class*="st-key-card_"] [data-testid=stHeading] h3,.st-key-hero [data-testid=stHeading] h3{
  font-family:var(--cl-head);
  text-transform:none;letter-spacing:0;font-size:1.65rem;line-height:1.15;border:0;padding:0;margin:0}
.st-key-hero{border-radius:14px;padding:16px 20px;border:1px solid var(--cl-line);
  background:linear-gradient(90deg,var(--team-soft,#eef4fc),#fff 70%)}

/* scorebug */
.cl-bug{position:relative;display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);
  align-items:center;
  background:#fff;border:1px solid var(--cl-line);border-radius:14px;overflow:hidden;
  padding:20px 18px 14px;
  box-shadow:0 1px 3px rgba(16,24,40,.08);font-variant-numeric:tabular-nums}
.cl-bug::before{content:"";position:absolute;left:0;right:0;top:0;height:5px;
  background:linear-gradient(90deg,var(--a) 0 50%,var(--h) 50% 100%)}
.cl-side{display:flex;align-items:center;gap:14px;min-width:0}
.cl-side.home{flex-direction:row-reverse;text-align:right}
.cl-logo{width:64px;height:64px;object-fit:contain;flex:none}
.cl-nologo{display:inline-flex;align-items:center;justify-content:center;border-radius:50%;
  background:var(--cl-soft);
  color:var(--cl-muted);font:700 .8rem/1 var(--cl-head)}
.cl-id{min-width:0}
.cl-abbr{font:700 1.55rem/1 var(--cl-head);letter-spacing:.02em;color:var(--c)}
.cl-nick{font-size:.85rem;color:var(--cl-muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cl-meta{display:flex;flex-wrap:wrap;align-items:center;gap:4px 10px;margin-top:6px}
.cl-side.home .cl-meta{justify-content:flex-end}
.cl-pips{display:inline-flex;gap:4px}
.cl-pips i{width:16px;height:5px;border-radius:3px;background:#dde1e6}
.cl-pips i.on{background:var(--c)}
.cl-ftg{font-size:.72rem;color:#98a0ab}
.cl-ftg.on{color:var(--c);font-weight:600}
.cl-sc{display:flex;align-items:center;gap:10px;margin-left:auto}
.cl-side.home .cl-sc{margin-left:0;margin-right:auto;flex-direction:row-reverse}
.cl-score{font:700 2.9rem/1 var(--cl-head)}
.cl-ball{display:inline-block;flex:none;width:12px;height:12px;border-radius:50%;visibility:hidden;
  background:radial-gradient(circle at 35% 35%,#ffab6b,#e0601a 70%);box-shadow:inset 0 0 0 1px rgba(0,0,0,
  .25)}
.cl-ball.on{visibility:visible}
.cl-mid{text-align:center;padding:0 16px;min-width:7.5rem}
.cl-per{font:600 .78rem/1 Inter,sans-serif;letter-spacing:.09em;text-transform:uppercase;
  color:var(--cl-muted)}
.cl-clock{font:700 2.1rem/1.15 var(--cl-head);color:var(--cl-text)}
.cl-tag{display:inline-block;margin-top:4px;padding:2px 9px;border-radius:999px;background:var(--cl-soft);
  color:var(--cl-muted);font:700 .66rem/1.5 Inter,sans-serif;letter-spacing:.07em;
  text-transform:uppercase}
.cl-tag.hot{background:#d92d20;color:#fff}
.cl-tag.none{visibility:hidden}
@media (max-width:640px){.cl-bug{padding:16px 10px 10px}.cl-logo{width:40px;height:40px}.cl-score{
  font-size:2rem}
  .cl-abbr{font-size:1.2rem}.cl-mid{padding:0 8px;min-width:5.5rem}.cl-clock{font-size:1.6rem}
  .cl-nick,.cl-ftg{display:none}.cl-side{gap:8px}}

@media (max-width:480px){.cl-side:has(.cl-sc) .cl-id{display:none}.cl-logo{width:36px;height:36px}
  .cl-mid{min-width:4.6rem;padding:0 4px}.cl-score{font-size:1.9rem}.cl-meta{display:none}}

/* banner */
.cl-banner{position:relative;display:flex;align-items:center;gap:18px;padding:16px 22px;
  border-radius:14px;
  overflow:hidden;background:var(--bg);color:var(--fg)}
.cl-banner::after{content:"";position:absolute;top:0;bottom:0;right:9%;width:34px;
  background:var(--stripe);
  transform:skewX(-18deg);opacity:.9}
.cl-banner img{width:64px;height:64px;object-fit:contain;background:#fff;border-radius:50%;padding:7px;
  flex:none}
.cl-bn{font:700 1.7rem/1.1 var(--cl-head);letter-spacing:.01em}
.cl-bs{font-size:.88rem;opacity:.85;margin-top:2px}
/* the game situation on the banner's right, behind the stripe */
.cl-banner.has-side::after{display:none}
.cl-bside{position:relative;margin-left:auto;padding-left:64px;text-align:right;
  font-variant-numeric:tabular-nums}
.cl-bside::before{content:"";position:absolute;left:12px;top:-40px;bottom:-40px;width:30px;
  background:var(--stripe);
  transform:skewX(-18deg);opacity:.9}
.cl-mop{font:600 .72rem/1 Inter,sans-serif;letter-spacing:.09em;text-transform:uppercase;opacity:.8}
.cl-moc{font:700 2.2rem/1.05 var(--cl-head);margin-top:2px}
.cl-mos{display:flex;align-items:center;justify-content:flex-end;gap:6px;
  font:700 .95rem/1.3 var(--cl-head);letter-spacing:.04em;text-transform:uppercase}
.cl-mon{font-size:.75rem;opacity:.8}
@media (max-width:640px){.cl-banner.has-side{flex-wrap:wrap}.cl-bside{flex-basis:100%;margin-left:0;
  padding:10px 0 0;
  text-align:left;display:flex;flex-wrap:wrap;align-items:baseline;gap:0 12px;
  border-top:1px solid color-mix(in srgb,var(--fg) 25%,transparent)}
  .cl-bside::before{display:none}.cl-moc{font-size:1.6rem}.cl-mos{justify-content:flex-start}}

/* a team's rates as stat tiles, each with a strip of all the teams */
.cl-rates{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.cl-rt{background:#fff;border:1px solid var(--cl-line);border-radius:12px;padding:12px 14px 10px;
  box-shadow:0 1px 2px rgba(16,24,40,.05)}
.cl-rl{font-size:.8rem;color:var(--cl-muted)}
.cl-rl [title]{text-decoration:underline dotted;text-underline-offset:3px;cursor:help}
.cl-rv{display:flex;align-items:center;flex-wrap:wrap;gap:4px 8px;margin-top:2px}
.cl-rv b{font:700 1.9rem/1.1 var(--cl-head);color:var(--cl-text);font-variant-numeric:tabular-nums}
.cl-rd{padding:1px 8px;border-radius:999px;font-size:.75rem;font-weight:600;background:var(--cl-soft);
  color:var(--cl-muted)}
.cl-rd.up{background:#ecfdf3;color:#067647}
.cl-rd.down{background:#fef3f2;color:#b42318}
.cl-rs{position:relative;height:22px;margin:10px 0 6px}
.cl-rs::before{content:"";position:absolute;left:0;right:0;top:10px;height:2px;border-radius:1px;
  background:#eceff3}
.cl-rs i{position:absolute;top:7px;width:8px;height:8px;margin-left:-4px;border-radius:50%;
  background:rgba(102,112,133,.28)}
.cl-rs u,.cl-rk u{position:absolute;top:2px;width:2px;height:18px;margin-left:-1px;border-radius:1px;
  background:#475467}
.cl-rs em{position:absolute;top:4px;width:14px;height:14px;margin-left:-7px;border-radius:50%;
  background:var(--c);
  box-shadow:0 0 0 2px #fff,0 1px 3px rgba(16,24,40,.3)}
.cl-rk{display:flex;justify-content:space-between;font-size:.74rem;color:var(--cl-muted)}
.cl-rk span:first-child{font-weight:600;color:var(--cl-text)}
.cl-rk u{position:static;display:inline-block;height:10px;margin:0 5px -1px 0}

/* a team's card */
.cl-head{display:flex;align-items:center;gap:12px}
.cl-hlogo{width:44px;height:44px;object-fit:contain;flex:none}
.cl-hname{font:700 1.25rem/1.1 var(--cl-head);color:var(--c);text-transform:uppercase;
  letter-spacing:.03em}
.cl-hrole{display:flex;align-items:center;gap:6px;font-size:.8rem;color:var(--cl-muted)}
.cl-hrole .cl-ball{visibility:visible;width:10px;height:10px}
.cl-hrole .cl-ball.def{background:none;box-shadow:inset 0 0 0 2px var(--c)}
.cl-label{font:700 .7rem/1 Inter,sans-serif;letter-spacing:.08em;text-transform:uppercase;
  color:var(--cl-muted);
  margin-bottom:8px}

/* option bars */
.cl-opts{display:flex;flex-direction:column;gap:9px}
.cl-opt{display:grid;grid-template-columns:minmax(0,1fr) auto 3.2rem;column-gap:10px;row-gap:4px;
  align-items:baseline;
  font-variant-numeric:tabular-nums}
.cl-ol{font-size:.9rem;color:var(--cl-text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cl-ov{font-size:.9rem;font-weight:600}
.cl-od{font-size:.78rem;color:var(--cl-muted);text-align:right}
.cl-ot{grid-column:1/-1;height:6px;border-radius:3px;background:#eef0f3;overflow:hidden}
.cl-ot i{display:block;height:100%;border-radius:3px;background:color-mix(in srgb,var(--c) 30%,#fff)}
.cl-opt.best .cl-ol,.cl-opt.best .cl-ov{font-weight:700}
.cl-opt.best .cl-ot i{background:var(--c)}

/* the five on the floor */
.cl-floorbox{border-top:1px solid var(--cl-line);padding-top:10px}
.cl-floor{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px}
.cl-pl{display:flex;flex-direction:column;align-items:center;text-align:center;min-width:0}
.cl-hs{position:relative;display:block;width:54px;height:54px;border-radius:50%;overflow:hidden;flex:none;
  background:linear-gradient(180deg,#f1f3f6,#e3e7ec);box-shadow:inset 0 0 0 2px color-mix(in srgb,
  var(--c) 35%,#fff)}
.cl-hs::before{content:attr(data-i);position:absolute;inset:0;display:flex;align-items:center;
  justify-content:center;
  font:700 .95rem/1 var(--cl-head);color:#9aa2ad}
.cl-hs img{position:absolute;left:50%;bottom:0;height:90%;transform:translateX(-50%)}
.cl-pn{margin-top:5px;font-size:.8rem;font-weight:600;max-width:100%;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis}
.cl-ps{font-size:.7rem;color:var(--cl-muted);white-space:nowrap}
.cl-pb{height:38px;display:flex;flex-direction:column;align-items:center;gap:3px;margin-top:3px}
.cl-badge{padding:1px 6px;border-radius:999px;font:700 .6rem/1.5 Inter,sans-serif;letter-spacing:.05em;
  text-transform:uppercase;white-space:nowrap}
.cl-badge.star{background:var(--c);color:#fff}
.cl-badge.weakest,.cl-badge.foul{background:#fff4ec;color:#b54708;box-shadow:inset 0 0 0 1px #fbd3b4}
.cl-badge.out{background:#fee4e2;color:#b42318}

.cl-pre{display:none}
.cl-biglogo{display:block;width:76px;height:76px;object-fit:contain}

/* a lineup as a box score */
.cl-lineup{font-variant-numeric:tabular-nums}
.cl-lr{display:grid;grid-template-columns:46px minmax(0,1fr) repeat(3,2.8rem);align-items:center;
  column-gap:10px;padding:7px 0;border-top:1px solid var(--cl-line)}
.cl-lh{padding:0 0 6px;border-top:0;font:700 .68rem/1 Inter,sans-serif;letter-spacing:.07em;
  text-transform:uppercase;color:var(--cl-muted)}
.cl-lh span:nth-child(n+3),.cl-lv{text-align:right}
.cl-lr .cl-hs{width:44px;height:44px}
.cl-ln{font-size:.92rem;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cl-lb{display:flex;flex-wrap:wrap;gap:4px;margin-top:2px;min-height:16px}
.cl-lv{font-size:.92rem}
/* multiselect chips in the card's team color */
[class*="st-key-card_"] [data-tag]{background:var(--team);color:var(--team-on,#fff)}
[class*="st-key-card_"] [data-tag] *{color:var(--team-on,#fff)}

/* scoreboard tiles */
.cl-tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.cl-tile{position:relative;background:#fff;border:1px solid var(--cl-line);border-radius:12px;
  padding:12px 14px 10px;
  overflow:hidden;box-shadow:0 1px 2px rgba(16,24,40,.05);font-variant-numeric:tabular-nums}
.cl-tile::before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;
  background:linear-gradient(180deg,var(--a) 0 50%,var(--h) 50% 100%)}
.cl-tile.hot{border-color:#f5b8b2;box-shadow:0 0 0 2px #fde2df}
.cl-trow{display:flex;align-items:center;gap:10px;padding:3px 0;color:var(--cl-muted)}
.cl-trow.lead{color:var(--cl-text);font-weight:700}
.cl-tlogo{width:28px;height:28px;object-fit:contain;flex:none}
.cl-tname{flex:1;font-size:.95rem}
.cl-tsc{font:700 1.3rem/1 var(--cl-head)}
.cl-tstat{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:6px;
  padding-top:7px;
  border-top:1px solid var(--cl-line);font-size:.78rem;color:var(--cl-muted)}
.cl-tstat .cl-tag{margin:0}

/* play-by-play */
.cl-pbp{border:1px solid var(--cl-line);border-radius:12px;overflow:hidden;background:#fff}
.cl-pr{display:grid;grid-template-columns:34px minmax(0,1fr) auto;gap:12px;align-items:start;
  padding:11px 14px;
  border-top:1px solid var(--cl-line)}
.cl-pr:first-child{border-top:0}
.cl-pr.scored{background:#fbfcfd}
.cl-plogo{width:30px;height:30px;object-fit:contain}
.cl-plogo.cl-nologo{background:none}
.cl-pc{font-size:.72rem;font-weight:600;color:var(--cl-muted);letter-spacing:.03em}
.cl-ptext{font-size:.92rem;color:var(--cl-text);margin:1px 0 4px}
.cl-pbest{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:.78rem;color:var(--cl-muted)}
.cl-pa b{color:var(--cl-text);font-weight:600}
.cl-pa.ball::before{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;
  margin-right:5px;
  background:#e0601a;vertical-align:1px}
.cl-psc{text-align:right;font:700 1.05rem/1.2 var(--cl-head);font-variant-numeric:tabular-nums;
  white-space:nowrap}
.cl-psc em{display:block;font:700 .68rem/1.4 Inter,sans-serif;font-style:normal;color:var(--c);
  letter-spacing:.03em}
""".replace("HEAD", HEAD)


def style() -> str:
    return f"<style>{CSS}</style>"
