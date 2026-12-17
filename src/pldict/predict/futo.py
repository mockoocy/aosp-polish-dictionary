"""FUTO Keyboard's tokens.

FUTO_SYMBOLS are the user-defined symbols of FUTO's English model
"""

# ruff: noqa: Q000, E501  -- a verified verbatim copy, kept as printed from the model

from string import ascii_uppercase

FUTO_SYMBOLS = (
    '<FUTO0>', '<FUTO1>', '<FUTO2>', '<FUTO3>', '<FUTO4>', '<FUTO5>', '<FUTO6>',
    '<FUTO7>', '<FUTO8>', '<FUTO9>', '<FUTO10>', '<FUTO11>', '<FUTO12>', '<FUTO13>',
    '<FUTO14>', '<FUTO15>', '<FUTO16>', '<FUTO17>', '<FUTO18>', '<FUTO19>',
    '<FUTO20>', '<FUTO21>', '<FUTO22>', '<FUTO23>', "'d▁", "'ll▁", "'re▁", "'s▁",
    "'ve▁", "I'd▁", "I'll▁", "I'm▁", "I've▁", "ain't▁", "aren't▁", "can't▁",
    "could've▁", "couldn't▁", "didn't▁", "doesn't▁", "don't▁", "hadn't▁", "hasn't▁",
    "haven't▁", "he'd▁", "he'll▁", "he's▁", "here's▁", "how'd▁", "how're▁", "how's▁",
    "i'd▁", "i'll▁", "i'm▁", "i've▁", "isn't▁", "it'd▁", "it'll▁", "it's▁", "let's▁",
    "might've▁", "must've▁", "mustn't▁", "needn't▁", "o'clock▁", "she'd▁", "she'll▁",
    "she's▁", "should've▁", "shouldn't▁", "that'd▁", "that'll▁", "that's▁",
    "there'd▁", "there'll▁", "there're▁", "there's▁", "they'd▁", "they'll▁",
    "they're▁", "they've▁", "this'll▁", "wasn't▁", "we'd▁", "we'll▁", "we're▁",
    "we've▁", "weren't▁", "what'd▁", "what'll▁", "what're▁", "what's▁", "where'd▁",
    "where's▁", "who'd▁", "who'll▁", "who're▁", "who's▁", "who've▁", "why'd▁",
    "won't▁", "would've▁", "wouldn't▁", "you'd▁", "you'll▁", "you're▁", "you've▁",
    '.▁', ',▁', '?▁', '!▁', '...▁', '-▁', ')▁', ']▁', '>▁', '+▁', '"▁', ':▁', ';▁',
    '=▁', '%▁', '\t', '\n', '\x0b', '\x0c', '\r', ' ', '!', '"', '#', '$', '%', '&',
    "'", '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6',
    '7', '8', '9', ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '`',
    '{', '|', '}', '~', '<XBU>', '<XBC>', '<XEC>', '<XC0>', '<XC1>', '<XC2>', '<XC3>',
    '<XC4>', '<CHAR_A>', '<CHAR_B>', '<CHAR_C>', '<CHAR_D>', '<CHAR_E>', '<CHAR_F>',
    '<CHAR_G>', '<CHAR_H>', '<CHAR_I>', '<CHAR_J>', '<CHAR_K>', '<CHAR_L>',
    '<CHAR_M>', '<CHAR_N>', '<CHAR_O>', '<CHAR_P>', '<CHAR_Q>', '<CHAR_R>',
    '<CHAR_S>', '<CHAR_T>', '<CHAR_U>', '<CHAR_V>', '<CHAR_W>', '<CHAR_X>',
    '<CHAR_Y>', '<CHAR_Z>', '_EV0▁', '_EV1▁', '_EV2▁', '_EV3▁', '_EV4▁', '_EV5▁',
    '_EV6▁', '_EV7▁', '_EV8▁', '_EV9▁', '_EV10▁', '_EV11▁', '_EV12▁', '_EV13▁',
    '_EV14▁', '_EV15▁', '_EV16▁', '_EV17▁', '_EV18▁', '_EV19▁', '_EV20▁', '_EV21▁',
    '_EV22▁', '_EV23▁', '_EV24▁', '_EV25▁', '_EV26▁', '_EV27▁', '_EV28▁', '_EV29▁',
    '_EV30▁', '_EV31▁', '😂', '❤', '😭', '😍', '😊', '😔', '💕', '😘', '😒', '😩', '😁', '🔥',
    '🙏', '☺', '👍', '😅', '👀', '😉', '👌', '😏', '✨', '💔', '😌', '😎', '💜', '💙', '✅', '😢',
    '😳', '💯', '💖', '🎶', '🙌', '⬅', '😋', '🙈', '💀', '😄', '💗', '✌', '👉', '😞', '💛', '😜',
    '👏', '😑', '😆', '😴', '🌹', '😐', '😪', '😕', '💪', '😀', '💞', '😡', '💚', '🎉', '😱', '👇',
    '😈', '😃', '🌸', '💋',
)  # fmt: skip

# Ids the keyboard's native code looks up; the 26 letters must be consecutive.
FUTO_IDS = {"<XBU>": 174, "<XBC>": 175, "<XEC>": 176} | {
    f"<CHAR_{c}>": 182 + i for i, c in enumerate(ascii_uppercase)
}
