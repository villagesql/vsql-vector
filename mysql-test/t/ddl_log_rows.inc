# Print the number of records in the DDL log.
SET SESSION debug = '+d,skip_dd_table_access_check';
SELECT COUNT(*) AS ddl_log_rows FROM mysql.innodb_ddl_log;
SET SESSION debug = '-d,skip_dd_table_access_check';
