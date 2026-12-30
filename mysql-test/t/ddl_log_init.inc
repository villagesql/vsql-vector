# Common setup of the DDL log tests: a general tablespace, DDL log printing, and
# the counts of what print_segment_frees.inc and print_free_tree_replays.inc
# have already seen in the error log.

--source include/have_debug.inc
--source include/not_valgrind.inc
--source include/not_crashrep.inc

# Start from a freshly restarted server so that the crashes do not discard
# information accumulated by preceding tests sharing this mysqld.
--source include/restart_mysqld.inc

# The error log is not reset between runs or tests sharing this mysqld, so
# remember what is already in it.
--perl
use strict;
my $dir = $ENV{MYSQLTEST_VARDIR};
my ($frees, $replays) = (0, 0);
open(my $fh, "<", "$dir/log/mysqld.1.err") or die $!;
while (<$fh>) {
  $frees++ if /InnoDB: Freed \d+ storage segments/;
  $replays++ if /DDL log replay : \[DDL record: FREE,/;
}
close($fh);
open(my $sf, ">", "$dir/tmp/segment_frees_seen.txt") or die $!;
print $sf "$frees\n";
close($sf);
open(my $rf, ">", "$dir/tmp/free_tree_replays_seen.txt") or die $!;
print $rf "$replays\n";
close($rf);
EOF

INSTALL EXTENSION vsql_vector;
CREATE TABLESPACE ts1 ADD DATAFILE 'ts1.ibd';
SET GLOBAL innodb_print_ddl_logs = ON;
