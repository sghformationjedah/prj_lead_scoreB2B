import duckdb

con = duckdb.connect()
print(con.execute("""
    SELECT
        trancheEffectifsUniteLegale,
        COALESCE(categorieEntreprise, 'INCONNU') AS cat,
        COUNT(*) AS nb,
        ROUND(AVG(defaillance) * 100, 2) AS taux_def_pct
    FROM 'data/raw/btp43_dataset_ray.parquet'
    WHERE trancheEffectifsUniteLegale = 'NN' OR trancheEffectifsUniteLegale IS NULL
    GROUP BY 1, 2
    ORDER BY nb DESC
""").df())