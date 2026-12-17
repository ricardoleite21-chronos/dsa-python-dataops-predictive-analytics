-- 01 KPIs
SELECT COUNT(*) AS runs, SUM(sla_breach) AS breaches, SUM(failed) AS failures,
 ROUND(AVG(duration_min),2) AS mean_duration_min, ROUND(AVG(sla_breach)*100,2) AS breach_pct
FROM pipeline_runs;
-- 02 Family comparison
SELECT family, COUNT(*) AS runs, SUM(sla_breach) AS breaches,
 ROUND(AVG(sla_breach)*100,2) AS breach_pct, ROUND(AVG(duration_min),2) AS mean_duration_min
FROM pipeline_runs GROUP BY family ORDER BY breach_pct DESC;
-- 03 Temporal aggregation
SELECT SUBSTR(started_at,1,10) AS day, COUNT(*) AS runs,
 SUM(sla_breach) AS breaches, ROUND(SUM(duration_min),2) AS total_duration_min
FROM pipeline_runs GROUP BY day ORDER BY day;
-- 04 Queue bands
SELECT CASE WHEN queue_depth<3 THEN 'low' WHEN queue_depth<6 THEN 'medium' ELSE 'high' END AS band,
 COUNT(*) AS runs, ROUND(AVG(sla_breach)*100,2) AS breach_pct
FROM pipeline_runs GROUP BY band;
-- 05 Daily rolling seven-day historical breach count
WITH daily AS (SELECT SUBSTR(started_at,1,10) AS day, SUM(sla_breach) AS breaches
 FROM pipeline_runs GROUP BY day)
SELECT day, breaches, SUM(breaches) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rolling_7d
FROM daily ORDER BY day;
