# Print the number of FREE (B-tree) records replayed since the previous call,
# counted from the error log. ddl_log_init.inc records the number already in the
# log.

--perl
use strict;
my $dir = $ENV{MYSQLTEST_VARDIR};
my $n = 0;
open(my $fh, "<", "$dir/log/mysqld.1.err") or die $!;
while (<$fh>) { $n++ if /DDL log replay : \[DDL record: FREE,/; }
close($fh);
open(my $rf, "<", "$dir/tmp/free_tree_replays_seen.txt") or die $!;
my $seen = <$rf>;
close($rf);
chomp($seen);
print "FREE tree replays: ", $n - $seen, "\n";
open($rf, ">", "$dir/tmp/free_tree_replays_seen.txt") or die $!;
print $rf "$n\n";
close($rf);
EOF
