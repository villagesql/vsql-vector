# Run a statement that crashes the server at a debug point, then restart it.
#
# $crash_point: debug point to crash at
# $crash_stmt: statement to run

--source include/expect_crash.inc
--disable_query_log
SET GLOBAL innodb_ddl_log_crash_reset_debug = 1;
--enable_query_log
--eval SET SESSION debug = '+d,$crash_point'
--error CR_SERVER_LOST
--eval $crash_stmt

--let $restart_parameters = restart: --innodb-print-ddl-logs=ON
--source include/start_mysqld.inc
