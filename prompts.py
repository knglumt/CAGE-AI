"""Prompts used for every question (the same prompts apply to all questions)."""

ANNOTATE_SYSTEM = (
    "You are an exam assistant. You align a student's source code with an annotated "
    "reference solution and place assessment comment blocks into the student's code. "
    "You never modify the student's code itself."
)

ANNOTATE_USER = """The REFERENCE CODE below is divided into {n} gradable segments. Each segment starts with an
assessment block of the form:

/** ASSESSMENT
 * @grade <points> pts
 * @feedback <what the segment checks>
 */

Segment points: {points_list}

REFERENCE CODE:
<<<REFERENCE
{ref_code}
REFERENCE>>>

STUDENT CODE:
<<<STUDENT
{student_code}
STUDENT>>>

TASK
Return the STUDENT CODE with exactly {n} assessment blocks inserted, one for each reference segment, in the
same order as the reference (segment 1 first). Put each block immediately before the student code that
implements that reference segment.

Rules:
1. Copy the student code EXACTLY (including the first-line tag such as /*RefCode2*/ if present). Do not fix,
   reformat, rename, add or delete any code.
2. Use this block format for every block:
/** ASSESSMENT
 * @grade <earned points> pts
 * @feedback <short feedback, empty if the segment is fully correct>
 */
3. <earned points> is the points the student earned for that segment: between 0 and the reference points of
   that segment (integers).
4. If the student has no code for a segment, still insert its block at the most plausible place (after the
   previous segment's code) with @grade 0 pts and @feedback Missing.
5. Code before the first segment (e.g. the method signature) stays above the first block.
6. Output only the annotated code. No markdown fences, no explanations."""

ESTIMATE_SYSTEM = (
    "You are a strict but fair programming-exam grader. You grade one segment of a student's code against "
    "the matching segment of a reference solution and answer only with JSON."
)

ESTIMATE_USER = """FULL REFERENCE CODE (for context):
<<<REFERENCE
{ref_code}
REFERENCE>>>

REFERENCE SEGMENT {index} of {n} ({max_score} pts) - what it checks: {ref_feedback}
<<<REF_SEGMENT
{ref_segment}
REF_SEGMENT>>>

STUDENT SEGMENT (the student's code for this segment):
<<<STUDENT_SEGMENT
{student_segment}
STUDENT_SEGMENT>>>

Grade the student segment against the reference segment. Judge logical/functional equivalence of what the
segment is supposed to check, not formatting or variable names. Minor syntax slips may lose a little credit;
wrong or missing logic loses the points. An empty segment gets 0.

Give an integer score from 0 up to {max_score}. Answer with JSON only:
{{"score": <integer 0..{max_score}>, "feedback": "<one short sentence>"}}"""
