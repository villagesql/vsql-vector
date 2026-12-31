--echo # Cleanup
--remove_file $MYSQLTEST_VARDIR/tmp/segment_frees_seen.txt
--remove_file $MYSQLTEST_VARDIR/tmp/free_tree_replays_seen.txt
SET GLOBAL innodb_print_ddl_logs = OFF;
DROP TABLESPACE ts1;
UNINSTALL EXTENSION vsql_vector;
