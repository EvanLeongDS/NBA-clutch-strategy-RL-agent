-- Decision labels for every possession, the clutch subset, and the
-- validation set of real game states at the 2:00 mark.

-- --------------------------------------------------------------------------
-- What did each team *choose* on this possession?
--
-- def_action  (the defense's choice)
--   foul_trailing  trailing team fouls on purpose to stop the clock:
--                  non-shooting foul, before any shot, within 6s of the
--                  possession starting, with <= 60s left
--   foul_up3       leading by exactly 3 with <= 12s left, fouls before a shot
--                  (to stop a tying 3)
--   defend         anything else
--
-- off_action  (the offense's choice; NULL when the defense fouled first)
--   shoot2 / shoot3  first shot attempt (fouled misses count, by FT trip size)
--   hold             deliberately ran the clock: with the shot clock off, first
--                    attempt at <= 5s on the game clock (last shot, any margin);
--                    with it on, >= 18s used AND tied or leading (a trailing
--                    team that uses 18s had a long possession, not a choice)
--   run_out_clock    no attempt and the period ended (leading team dribbles out)
--   turnover         turned it over before any attempt
--   other            e.g. non-shooting foul in the bonus, jump ball
--
-- These thresholds are heuristics; tests/test_labels.py checks them against
-- a hand-labeled sample.
-- --------------------------------------------------------------------------
CREATE OR REPLACE VIEW staging.possession_labels AS
WITH base AS (
    SELECT p.*,
           g.season,
           g.season_type,
           p.start_clock < 24                       AS shot_clock_off,
           p.start_clock - p.first_def_foul_clock   AS secs_to_def_foul,
           p.start_clock - p.first_attempt_clock    AS secs_to_attempt
    FROM staging.possessions p
    JOIN raw.games g USING (game_id)
),
def AS (
    -- Intentional fouls: a non-shooting foul before any shot by a defense that is trailing
    -- (or up 3 late). Counted when it is logged as a take foul, when it comes right after the
    -- inbound, or when the shot clock is off (a trailing defense must foul to get the ball back).
    SELECT b.*,
           CASE
               WHEN b.first_def_foul_before_fga
                AND b.first_def_foul_subtype IN ('Personal', 'Personal Take', 'Transition Take', 'Inbound')
                AND b.margin_start > 0                 -- defense is trailing
                AND (b.first_def_foul_subtype IN ('Personal Take', 'Transition Take')
                     OR (b.start_clock <= 60 AND b.secs_to_def_foul <= 6)
                     OR b.start_clock < 24)
               THEN 'foul_trailing'
               WHEN b.first_def_foul_before_fga
                AND b.first_def_foul_subtype IN ('Personal', 'Personal Take', 'Transition Take', 'Inbound')
                AND b.margin_start = -3                -- defense is up 3
                AND (b.first_def_foul_clock <= 12
                     OR b.first_def_foul_subtype IN ('Personal Take', 'Transition Take'))
               THEN 'foul_up3'
               ELSE 'defend'
           END AS def_action
    FROM base b
)
SELECT d.*,
       CASE
           WHEN d.def_action <> 'defend' THEN NULL
           -- the defense fouled in the penalty before the first attempt, and the free throws end
           -- the possession: no offensive decision (inbound, away-from-play, clear-path and
           -- flagrant fouls give the ball back, so the offense still decides afterward)
           WHEN d.first_def_foul_before_fga
            AND d.first_def_foul_subtype NOT IN ('Shooting', 'Inbound', 'Away From Play', 'Clear Path',
                                                  'Flagrant Type 1', 'Flagrant Type 2')
            AND coalesce(d.first_def_foul_ftg, 0) = 0
            AND (d.first_attempt_clock IS NULL OR d.first_def_foul_clock >= d.first_attempt_clock)
           THEN 'other'
           WHEN d.first_attempt_value IS NULL AND d.tov > 0 THEN 'turnover'
           WHEN d.first_attempt_value IS NULL AND d.end_reason = 'period_end' THEN 'run_out_clock'
           WHEN d.first_attempt_value IS NULL THEN 'other'
           -- shot clock off: held for the last shot, with time to have done otherwise
           WHEN (d.shot_clock_off AND d.first_attempt_clock <= 5 AND d.start_clock >= 12)
             OR (NOT d.shot_clock_off AND d.secs_to_attempt >= 18 AND d.margin_start >= 0)
           THEN 'hold'
           ELSE 'shoot' || d.first_attempt_value
       END AS off_action,
       CASE
           WHEN d.first_attempt_value IS NULL THEN NULL
           WHEN d.secs_to_attempt <= 7 THEN 'quick'
           WHEN (d.shot_clock_off AND d.first_attempt_clock <= 5 AND d.start_clock >= 12)
             OR (NOT d.shot_clock_off AND d.secs_to_attempt >= 18) THEN 'late'
           ELSE 'normal'
       END AS off_tempo   -- quick / normal / late: timing only, not a decision
FROM def d;


-- --------------------------------------------------------------------------
-- Outlier screening. A game is used to fit the model only if the parser
-- reconstructed it cleanly AND it was played in normal conditions.
--   dq_ok          score reconciles with the box score, <= 2 inferred
--                  possession boundaries, <= 1 fouls-to-give disagreement with
--                  the scorer, clock never runs backwards, and home/away
--                  possession counts within 1 in every period
--   use_for_model  dq_ok and not a 2019-20 bubble game (no crowd, unusual
--                  shooting environment)
-- --------------------------------------------------------------------------
-- Materialized: it aggregates every possession, and the simulator queries join it often.
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_views WHERE schemaname = 'staging' AND viewname = 'game_quality') THEN
        DROP VIEW staging.game_quality;   -- created as a plain view by older versions
    END IF;
END $$;
DROP MATERIALIZED VIEW IF EXISTS staging.game_quality;
CREATE MATERIALIZED VIEW staging.game_quality AS
WITH balance AS (
    SELECT game_id, max(abs(n_home - n_away)) AS max_period_imbalance
    FROM (
        SELECT game_id, period,
               count(*) FILTER (WHERE offense_is_home)     AS n_home,
               count(*) FILTER (WHERE NOT offense_is_home) AS n_away
        FROM staging.possessions
        GROUP BY 1, 2
    ) x
    GROUP BY 1
),
flags AS (
    SELECT g.game_id, g.season, g.season_type, g.bubble, g.neutral_site,
           (d.pts_home_events = g.home_pts AND d.pts_away_events = g.away_pts) AS score_reconciles,
           d.inferred_boundaries,
           d.ftg_marker_mismatch,
           d.clock_backwards,
           b.max_period_imbalance
    FROM raw.games g
    JOIN staging.game_dq d USING (game_id)
    JOIN balance b USING (game_id)
)
SELECT f.*,
       (f.score_reconciles AND f.inferred_boundaries <= 2 AND f.ftg_marker_mismatch <= 1
        AND f.clock_backwards = 0 AND f.max_period_imbalance <= 1)           AS dq_ok,
       (f.score_reconciles AND f.inferred_boundaries <= 2 AND f.ftg_marker_mismatch <= 1
        AND f.clock_backwards = 0 AND f.max_period_imbalance <= 1
        AND NOT f.bubble)                                                   AS use_for_model
FROM flags f;
CREATE UNIQUE INDEX ON staging.game_quality (game_id);


-- Possessions that start in the last 2:00 of the 4th quarter or any overtime
-- with the score within 6.
CREATE OR REPLACE VIEW staging.clutch_possessions AS
SELECT *
FROM staging.possession_labels
WHERE period >= 4
  AND start_clock <= 120
  AND abs(margin_start) <= 6;


-- --------------------------------------------------------------------------
-- Validation set: the real game state at 2:00 of the 4th quarter, for every
-- game within 6 points at that moment, and who won.
-- --------------------------------------------------------------------------
CREATE OR REPLACE VIEW staging.entry_states AS
WITH score_at_2 AS (
    SELECT DISTINCT ON (game_id) game_id, score_home, score_away
    FROM staging.events
    WHERE period = 4 AND clock >= 120
    ORDER BY game_id, event_num DESC
),
poss_at_2 AS (   -- the possession in progress at 2:00
    SELECT DISTINCT ON (game_id)
           game_id, offense_team_id, offense_is_home,
           ftg_off_start, ftg_def_start, to_off_start, to_def_start
    FROM staging.possessions
    WHERE period = 4 AND end_clock < 120
    ORDER BY game_id, poss_num
),
max_period AS (
    SELECT game_id, max(period) AS last_period FROM staging.events GROUP BY game_id
)
SELECT g.game_id,
       g.season,
       g.season_type,
       g.home_team,
       g.away_team,
       s.score_home - s.score_away                                   AS margin_home,
       pa.offense_is_home,
       CASE WHEN pa.offense_is_home THEN s.score_home - s.score_away
            ELSE s.score_away - s.score_home END                     AS margin_offense,
       -- inside 2:00 a team can have at most 1 foul to give
       least(pa.ftg_off_start, 1)                                    AS ftg_offense,
       least(pa.ftg_def_start, 1)                                    AS ftg_defense,
       pa.to_off_start                                               AS timeouts_offense,
       pa.to_def_start                                               AS timeouts_defense,
       g.home_win,
       (pa.offense_is_home = g.home_win)                             AS offense_win,
       mp.last_period > 4                                            AS went_to_ot
FROM raw.games g
JOIN score_at_2 s USING (game_id)
JOIN poss_at_2 pa USING (game_id)
JOIN max_period mp USING (game_id)
WHERE abs(s.score_home - s.score_away) <= 6;
