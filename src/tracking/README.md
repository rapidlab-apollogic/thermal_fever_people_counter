# SORT

Modified copy of [SORT](https://github.com/abewley/sort) by Alex Bewley et al.,
described in [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763) (ICIP 2016).

Modified in 2022–2023 for thermal-fever:

- removed the MOT benchmark demo (`parse_args`, `__main__`) and the plotting imports
- track IDs wrap around to 0 after 90, so inference can run continuously
- added logging through the project's `logger`

Licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).
