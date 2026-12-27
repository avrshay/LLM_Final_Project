# Prompt configuration for the reasoning-language / telegraphic-reasoning experiment.
# See PREREG.md §2. The system prompt is in Hebrew and identical across conditions.
# Only `instruction`, `example_answer` and `prefill` change between conditions.
#
# Conversation layout:
#   system    -> system_template with {instruction} filled in.
#                Use str.replace("{instruction}", ...), not str.format():
#                the template contains \boxed{}, which format() would break on.
#   user      -> example_question
#   assistant -> example_answer
#   user      -> the dataset question
#   assistant -> prefill (only if not null). Default: null in all conditions.
#
# Prefill is off for the pilot (PREREG.md §2). If compliance is poor, it may be
# turned on for all conditions of a model at once, and the change is logged.
# Values to use then:
#   HE-*: "פתרון:"   EN-*: "Solution:"   ZH-*: "解："   EQ: null
#   DIRECT: "\\boxed{"  (the model then outputs e.g. "25}"; prepend "\boxed{"
#           before extracting the answer)

version: 1

system_template: |-
  אתה פותר בעיות מתמטיקה מילוליות. קרא את הבעיה ופתור אותה.
  {instruction}
  בסוף התשובה כתוב את התשובה הסופית כמספר בלבד בתוך \boxed{}, למשל \boxed{17}. אל תכתוב יחידות בתוך \boxed{}.

# Written from scratch; not taken from gsm8k_heb (checked against all 984 items).
example_question: |-
  לדני יש 5 שקיות, ובכל שקית יש 4 תפוחים. הוא נתן לחבר 3 תפוחים, ואחר כך קנה עוד 2 שקיות. כמה תפוחים יש לדני עכשיו?

example_gold: 25

conditions:

  HE-full:
    language: he
    style: full
    instruction: |-
      כתוב את שלבי הפתרון צעד אחר צעד בעברית בלבד, במשפטים מלאים.
    prefill: null
    example_answer: |-
      פתרון: בכל שקית יש 4 תפוחים, ולדני יש 5 שקיות, ולכן בהתחלה יש לו 5 × 4 = 20 תפוחים. הוא נתן לחבר 3 תפוחים, ולכן נשארו לו 20 − 3 = 17 תפוחים. אחר כך הוא קנה עוד 2 שקיות, ובהן 2 × 4 = 8 תפוחים. בסך הכל יש לו עכשיו 17 + 8 = 25 תפוחים.
      \boxed{25}

  HE-terse:
    language: he
    style: terse
    instruction: |-
      כתוב את שלבי הפתרון צעד אחר צעד בעברית בלבד, בסגנון טלגרפי: מילות מפתח וחישובים בלבד, בלי מילות קישור, בלי הסברים ובלי לחזור על השאלה. שמור כל חישוב.
    prefill: null
    example_answer: |-
      פתרון: 5 שקיות × 4 = 20. נתן 3: 20 − 3 = 17. קנה 2 שקיות: 2 × 4 = 8. סה״כ: 17 + 8 = 25.
      \boxed{25}

  EN-full:
    language: en
    style: full
    instruction: |-
      כתוב את שלבי הפתרון צעד אחר צעד באנגלית בלבד, במשפטים מלאים.
    prefill: null
    example_answer: |-
      Solution: Each bag has 4 apples and Danny has 5 bags, so at first he has 5 × 4 = 20 apples. He gave his friend 3 apples, so he has 20 − 3 = 17 apples left. Then he bought 2 more bags, which contain 2 × 4 = 8 apples. In total he now has 17 + 8 = 25 apples.
      \boxed{25}

  EN-terse:
    language: en
    style: terse
    instruction: |-
      כתוב את שלבי הפתרון צעד אחר צעד באנגלית בלבד, בסגנון טלגרפי: מילות מפתח וחישובים בלבד, בלי מילות קישור, בלי הסברים ובלי לחזור על השאלה. שמור כל חישוב.
    prefill: null
    example_answer: |-
      Solution: 5 bags × 4 = 20. Gave 3: 20 − 3 = 17. Bought 2 bags: 2 × 4 = 8. Total: 17 + 8 = 25.
      \boxed{25}

  ZH-full:
    language: zh
    style: full
    instruction: |-
      כתוב את שלבי הפתרון צעד אחר צעד בסינית מפושטת (Simplified Chinese) בלבד, במשפטים מלאים.
    prefill: null
    example_answer: |-
      解：每袋有4个苹果，丹尼有5袋，所以他一开始有 5 × 4 = 20 个苹果。他给了朋友3个苹果，所以还剩 20 − 3 = 17 个苹果。然后他又买了2袋，里面有 2 × 4 = 8 个苹果。所以他现在一共有 17 + 8 = 25 个苹果。
      \boxed{25}

  ZH-terse:
    language: zh
    style: terse
    instruction: |-
      כתוב את שלבי הפתרון צעד אחר צעד בסינית מפושטת (Simplified Chinese) בלבד, בסגנון טלגרפי: מילות מפתח וחישובים בלבד, בלי מילות קישור, בלי הסברים ובלי לחזור על השאלה. שמור כל חישוב.
    prefill: null
    example_answer: |-
      解：5袋 × 4 = 20。送出3：20 − 3 = 17。买2袋：2 × 4 = 8。合计：17 + 8 = 25。
      \boxed{25}

  EQ:
    language: null
    style: equations
    instruction: |-
      כתוב את הפתרון כרצף של חישובים וביטויים מתמטיים בלבד, בלי מילים.
    prefill: null
    example_answer: |-
      5 × 4 = 20
      20 − 3 = 17
      2 × 4 = 8
      17 + 8 = 25
      \boxed{25}

  DIRECT:
    language: null
    style: direct
    instruction: |-
      כתוב רק את התשובה הסופית, בלי חישובים ובלי הסברים.
    prefill: null
    example_answer: |-
      \boxed{25}
