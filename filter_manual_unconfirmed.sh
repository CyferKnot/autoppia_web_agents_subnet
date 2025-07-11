#!/bin/bash

# Backup
cp unconfirmed_actions.log unconfirmed_actions.log.bak

# Keep only manual entries
grep -E "0578365e|4409d78f.*#28|2b0bf09b.*#(17|21|22|24)" unconfirmed_actions.log.bak > unconfirmed_actions.log

echo "✅ Filtered. Remaining entries:"
cat unconfirmed_actions.log
