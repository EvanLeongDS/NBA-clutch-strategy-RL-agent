-- Layers:
--   raw.*      data as delivered by the API (game results, player season stats)
--   staging.*  parsed play-by-play: normalized events and reconstructed possessions
--   marts.*    probability tables the simulator reads (built by 03_marts.sql)

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS marts;

DROP TABLE IF EXISTS raw.games CASCADE;
CREATE TABLE raw.games (
    game_id       text PRIMARY KEY,
    season        text NOT NULL,
    season_type   text NOT NULL,
    game_date     date NOT NULL,
    home_team_id  bigint NOT NULL,
    home_team     text NOT NULL,
    away_team_id  bigint NOT NULL,
    away_team     text NOT NULL,
    home_pts      int NOT NULL,
    away_pts      int NOT NULL,
    home_win      boolean NOT NULL,
    bubble        boolean NOT NULL,   -- 2019-20 Orlando restart: neutral site, no fans
    neutral_site  boolean NOT NULL,   -- Paris / Mexico City / NBA Cup knockouts (and the bubble)
    has_pbp       boolean NOT NULL
);

DROP TABLE IF EXISTS raw.player_season CASCADE;
CREATE TABLE raw.player_season (
    season        text NOT NULL,
    season_type   text NOT NULL,
    player_id     bigint NOT NULL,
    player_name   text,
    team_id       bigint,
    team          text,
    gp int, min double precision,
    fgm int, fga int, fg3m int, fg3a int, ftm int, fta int,
    oreb int, dreb int, tov int, pf int, pts int,
    PRIMARY KEY (season, season_type, player_id, team_id)
);

DROP TABLE IF EXISTS staging.events CASCADE;
CREATE TABLE staging.events (
    game_id            text NOT NULL,
    event_num          int NOT NULL,
    action_number      int,
    period             smallint NOT NULL,
    clock              double precision NOT NULL,   -- seconds left in the period
    team_id            bigint,
    is_home            boolean,
    etype              text NOT NULL,
    subtype            text,
    person_id          bigint,
    player_name        text,
    description        text,
    shot_value         smallint,
    shot_made          boolean,
    shot_distance      double precision,
    x                  double precision,
    y                  double precision,
    ft_num             smallint,
    ft_of              smallint,
    ft_kind            text,
    team_foul          boolean NOT NULL,
    foul_marker        text,
    points             smallint NOT NULL,
    score_home         int NOT NULL,
    score_away         int NOT NULL,
    score_home_feed    int,
    score_away_feed    int,
    poss_num           int,
    offense_team_id    bigint,
    rebound_kind       text,
    rebound_shot_value smallint,
    ftg_before         smallint,
    ft_foul_subtype    text,
    PRIMARY KEY (game_id, event_num)
);

DROP TABLE IF EXISTS staging.possessions CASCADE;
CREATE TABLE staging.possessions (
    game_id                   text NOT NULL,
    poss_num                  int NOT NULL,
    period                    smallint NOT NULL,
    offense_team_id           bigint NOT NULL,
    defense_team_id           bigint NOT NULL,
    offense_is_home           boolean NOT NULL,
    start_clock               double precision NOT NULL,
    end_clock                 double precision NOT NULL,
    duration                  double precision NOT NULL,
    start_score_off           int NOT NULL,
    start_score_def           int NOT NULL,
    margin_start              int NOT NULL,        -- offense minus defense
    points_off                int NOT NULL,
    points_def                int NOT NULL,
    end_reason                text NOT NULL,
    inferred_start            boolean NOT NULL,
    fga int NOT NULL, fg3a int NOT NULL, fgm int NOT NULL, fg3m int NOT NULL,
    fta int NOT NULL, ftm int NOT NULL, oreb int NOT NULL, tov int NOT NULL,
    first_fga_value           smallint,
    first_fga_clock           double precision,
    first_attempt_value       smallint,
    first_attempt_clock       double precision,
    last_fga_value            smallint,
    last_fga_clock            double precision,
    last_fga_made             boolean,
    ftg_off_start             smallint NOT NULL,
    ftg_def_start             smallint NOT NULL,
    to_off_start              smallint NOT NULL,
    to_def_start              smallint NOT NULL,
    def_fouls                 int NOT NULL,
    first_def_foul_subtype    text,
    first_def_foul_clock      double precision,
    first_def_foul_before_fga boolean,
    first_def_foul_ftg        smallint,
    off_timeouts              int NOT NULL,
    def_timeouts              int NOT NULL,
    PRIMARY KEY (game_id, poss_num)
);

-- Per-game parser diagnostics (from the parse step), used to screen outlier games.
DROP TABLE IF EXISTS staging.game_dq CASCADE;
CREATE TABLE staging.game_dq (
    game_id              text PRIMARY KEY,
    n_events             int NOT NULL,
    n_possessions        int NOT NULL,
    inferred_boundaries  int NOT NULL,
    clock_backwards      int NOT NULL,
    ftg_marker_checked   int NOT NULL,
    ftg_marker_mismatch  int NOT NULL,
    pts_home_events      int NOT NULL,
    pts_away_events      int NOT NULL,
    final_home_feed      int,
    final_away_feed      int
);

CREATE INDEX ON staging.events (game_id, period, clock);
CREATE INDEX ON staging.possessions (period, start_clock);
