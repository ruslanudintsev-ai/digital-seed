First dev attempt at preregistration 4f697ec completed shared, independent
and global, then failed at flat state-size serialization because the imported
LIFE001 module was not registered with pickle. No test lives were run.
Partial outputs are preserved here. The full command took 5.0 wall seconds
as observed by the tool. Charge a conservative 10 CPU seconds to every method
against the 300-second ceiling for this attempt. No parameters were selected
or changed from these outputs. Revision 2 changes only state serialization
and the resource accounting for this failed attempt.
