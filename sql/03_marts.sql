-- Probability tables for the simulator, built from clutch possessions
-- (last 2:00 of the 4th/OT, within 6). Sparse cells are shrunk toward a
-- parent rate (empirical Bayes / beta-binomial):
--     smoothed = (successes + k * parent_rate) / (trials + k)
-- Raw counts are kept so the simulator and dashboard can show sample sizes.

-- --------------------------------------------------------------------------
-- Clutch shot attempts, including fouled misses (which the feed records only
-- as the first FT of a 2- or 3-shot trip).
-- --------------------------------------------------------------------------
DROP TABLE IF EXISTS marts.shot_attempts CASCADE;
CREATE TABLE marts.shot_attempts AS
SELECT e.game_id, e.event_num, cp.season, cp.poss_num,
       e.shot_value                AS shot_value,
       e.clock,
       e.shot_made                 AS made,
       false                       AS fouled
FROM staging.events e
JOIN staging.clutch_possessions cp USING (game_id, poss_num)
WHERE e.etype = 'fg' AND e.team_id = cp.offense_team_id
UNION ALL
SELECT e.game_id, e.event_num, cp.season, cp.poss_num,
       e.ft_of, e.clock, false, true
FROM staging.events e
JOIN staging.clutch_possessions cp USING (game_id, poss_num)
WHERE e.etype = 'ft' AND e.ft_num = 1 AND e.ft_of IN (2, 3)
  AND e.ft_kind = 'normal' AND e.ft_foul_subtype = 'Shooting'
  AND e.team_id = cp.offense_team_id;


-- --------------------------------------------------------------------------
-- Make rate, shooting-foul rate and and-one rate by shot type and game clock.
-- Parent for shrinkage: the same shot type over ALL 4th-quarter/OT play.
-- --------------------------------------------------------------------------
DROP TABLE IF EXISTS marts.shot_rates;
CREATE TABLE marts.shot_rates AS
WITH bucketed AS (
    SELECT a.*,
           CASE WHEN a.clock > 24 THEN 'gt24'
                WHEN a.clock > 5  THEN '5_24'
                ELSE 'le5' END AS time_bucket
    FROM marts.shot_attempts a
),
and_ones AS (   -- made FG followed by a 1-shot trip from a shooting foul
    SELECT e.game_id, e.poss_num, count(*) AS n
    FROM staging.events e
    JOIN staging.clutch_possessions cp USING (game_id, poss_num)
    WHERE e.etype = 'ft' AND e.ft_of = 1 AND e.ft_kind = 'normal'
      AND e.ft_foul_subtype = 'Shooting' AND e.team_id = cp.offense_team_id
    GROUP BY 1, 2
),
cells AS (
    SELECT b.shot_value,
           b.time_bucket,
           count(*)                                         AS attempts,
           count(*) FILTER (WHERE NOT b.fouled)             AS fga,
           count(*) FILTER (WHERE b.made)                   AS fgm,
           count(*) FILTER (WHERE b.fouled)                 AS fouled,
           count(*) FILTER (WHERE b.made AND ao.n IS NOT NULL) AS and1
    FROM bucketed b
    LEFT JOIN and_ones ao
           ON ao.game_id = b.game_id AND ao.poss_num = b.poss_num AND b.made
    GROUP BY 1, 2
),
parent AS (
    SELECT e.shot_value,
           avg(e.shot_made::int)::double precision AS fg_pct_parent
    FROM staging.events e
    WHERE e.etype = 'fg' AND e.period >= 4
    GROUP BY 1
)
SELECT c.*,
       c.fgm::double precision / nullif(c.fga, 0)                        AS fg_pct_raw,
       (c.fgm + 50 * p.fg_pct_parent) / (c.fga + 50)                     AS fg_pct,
       c.fouled::double precision / c.attempts                           AS shooting_foul_rate,
       c.and1::double precision / nullif(c.fgm, 0)                       AS and1_rate,
       p.fg_pct_parent
FROM cells c
JOIN parent p USING (shot_value)
ORDER BY shot_value, time_bucket;


-- --------------------------------------------------------------------------
-- Free throws in the clutch (normal trips only), by season and overall.
-- --------------------------------------------------------------------------
DROP TABLE IF EXISTS marts.ft_rates;
CREATE TABLE marts.ft_rates AS
SELECT coalesce(cp.season, 'all')                      AS season,
       count(*)                                        AS fta,
       count(*) FILTER (WHERE e.shot_made)             AS ftm,
       avg(e.shot_made::int)::double precision         AS ft_pct
FROM staging.events e
JOIN staging.clutch_possessions cp USING (game_id, poss_num)
WHERE e.etype = 'ft' AND e.ft_kind = 'normal'
GROUP BY ROLLUP (cp.season)
ORDER BY 1;


-- --------------------------------------------------------------------------
-- Offensive rebound rate after a live miss, by what was missed (1 = FT).
-- --------------------------------------------------------------------------
DROP TABLE IF EXISTS marts.oreb_rates;
CREATE TABLE marts.oreb_rates AS
SELECT e.rebound_shot_value                                      AS missed_shot_value,
       count(*)                                                  AS rebounds,
       count(*) FILTER (WHERE e.rebound_kind = 'off')            AS oreb,
       avg((e.rebound_kind = 'off')::int)::double precision      AS oreb_rate
FROM staging.events e
JOIN staging.clutch_possessions cp USING (game_id, poss_num)
WHERE e.etype = 'rebound' AND e.rebound_kind IN ('off', 'def')
GROUP BY 1
ORDER BY 1;


-- --------------------------------------------------------------------------
-- Turnover rate per possession (when the defense did not foul on purpose).
-- --------------------------------------------------------------------------
DROP TABLE IF EXISTS marts.turnover_rates;
CREATE TABLE marts.turnover_rates AS
SELECT shot_clock_off,
       count(*)                                                    AS possessions,
       count(*) FILTER (WHERE off_action = 'turnover')             AS turnovers,
       avg((off_action = 'turnover')::int)::double precision       AS turnover_rate
FROM staging.clutch_possessions
WHERE def_action = 'defend'
GROUP BY 1
ORDER BY 1;


-- --------------------------------------------------------------------------
-- How long possessions take: empirical distribution (1-second bins) of the
-- seconds from possession start to the first attempt, by offensive action.
-- The simulator samples from these rather than using a mean.
-- --------------------------------------------------------------------------
DROP TABLE IF EXISTS marts.possession_time;
CREATE TABLE marts.possession_time AS
WITH x AS (
    SELECT off_action,
           shot_clock_off,
           greatest(0, floor(secs_to_attempt))::int AS secs
    FROM staging.clutch_possessions
    WHERE off_action IN ('shoot2', 'shoot3', 'hold')
    UNION ALL
    SELECT 'turnover', shot_clock_off, greatest(0, floor(duration))::int
    FROM staging.clutch_possessions
    WHERE off_action = 'turnover'
)
SELECT off_action,
       shot_clock_off,
       secs,
       count(*)                                                                 AS n,
       count(*)::double precision
           / sum(count(*)) OVER (PARTITION BY off_action, shot_clock_off)       AS p
FROM x
GROUP BY 1, 2, 3
ORDER BY 1, 2, 3;


-- --------------------------------------------------------------------------
-- Intentional fouls: seconds until the foul, and how often it sends the
-- offense to the line (vs. using up a foul to give).
-- --------------------------------------------------------------------------
DROP TABLE IF EXISTS marts.intentional_fouls;
CREATE TABLE marts.intentional_fouls AS
SELECT def_action,
       count(*)                                                        AS n,
       avg(secs_to_def_foul)                                           AS mean_secs_to_foul,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY secs_to_def_foul)   AS median_secs_to_foul,
       avg((first_def_foul_ftg = 0)::int)::double precision            AS p_free_throws,
       avg(points_off)::double precision                               AS mean_points_off,
       sum(ftm)::double precision / nullif(sum(fta), 0)                AS ft_pct
FROM staging.clutch_possessions
WHERE def_action <> 'defend'
GROUP BY 1;


-- --------------------------------------------------------------------------
-- What real coaches do: empirical action frequencies by time and margin
-- (offense's perspective). This is both a baseline policy and the default
-- opponent policy for the simulator.
-- --------------------------------------------------------------------------
DROP TABLE IF EXISTS marts.coach_policy;
CREATE TABLE marts.coach_policy AS
WITH b AS (
    SELECT *,
           CASE WHEN start_clock <= 6  THEN '000-006'
                WHEN start_clock <= 12 THEN '006-012'
                WHEN start_clock <= 24 THEN '012-024'
                WHEN start_clock <= 36 THEN '024-036'
                WHEN start_clock <= 60 THEN '036-060'
                WHEN start_clock <= 90 THEN '060-090'
                ELSE '090-120' END AS time_bucket
    FROM staging.clutch_possessions
),
off AS (
    SELECT 'offense' AS side, time_bucket, margin_start AS margin_offense,
           off_action AS action, count(*) AS n
    FROM b WHERE off_action IS NOT NULL
    GROUP BY 1, 2, 3, 4
),
def AS (
    SELECT 'defense', time_bucket, margin_start, def_action, count(*)
    FROM b
    GROUP BY 1, 2, 3, 4
),
u AS (SELECT * FROM off UNION ALL SELECT * FROM def)
SELECT u.*,
       u.n::double precision
           / sum(u.n) OVER (PARTITION BY side, time_bucket, margin_offense) AS p
FROM u
ORDER BY side, time_bucket, margin_offense, action;


-- --------------------------------------------------------------------------
-- Validation target: real win rate by state at 2:00 of the 4th.
-- --------------------------------------------------------------------------
DROP TABLE IF EXISTS marts.entry_states;
CREATE TABLE marts.entry_states AS SELECT * FROM staging.entry_states;

DROP TABLE IF EXISTS marts.empirical_win_rates;
CREATE TABLE marts.empirical_win_rates AS
SELECT margin_offense,
       count(*)                                        AS games,
       avg(offense_win::int)::double precision         AS offense_win_rate,
       avg(went_to_ot::int)::double precision          AS ot_rate
FROM marts.entry_states
GROUP BY 1
ORDER BY 1;
