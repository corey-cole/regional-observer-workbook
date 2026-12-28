from enum import StrEnum, auto


class Revision(StrEnum):
    v2007 = "2007"
    v2018 = "2018"
    UNKNOWN = auto()


# String value matches the directory name under assets
class FormName(StrEnum):
    PS1 = "PS-1"
    PS2 = "PS-2"
    PS3 = "PS-3"
    PS4 = "PS-4"
    PS5 = "PS-5"
    GEN1 = "GEN-1"
    GEN2 = "GEN-2"
    GEN3 = "GEN-3"
    GEN4 = "GEN-4"
    GEN5 = "GEN-5"
    GEN6 = "GEN-6"
    UNKNOWN = auto()


# Region names inside v2 <page>.schema.json
PS4_SAMPLING_DATA = "sample-data"
PS4_PAGE_TOTALS = "page-totals"
PS4_SAMPLING_PATTERNS = "sampling-patterns"
