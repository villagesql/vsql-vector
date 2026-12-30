# Print whether a tablespace uses at most one extent more than $base. A leaked
# index is larger than that.
#
# $used_query: query for the used extents of the tablespace
# $base: used extents to compare with

--let $used = `$used_query`
--disable_query_log
--eval SELECT $used - $base <= 1 AS not_grown
--enable_query_log
