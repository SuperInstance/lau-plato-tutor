use lau_plato_tutor::*;

fn score(question: &TutorQuestion, answer: &str) -> f64 {
    let space = MeaningSpace::new(8, DistanceMetric::Cosine);
    question.evaluate(&TutorResponse::new(answer), &space).score
}

#[test]
fn each_student_has_their_own_place() {
    let mut room = TutorRoom::new("physics");
    room.add_lesson(conservation_lesson());
    room.beam_in("a");
    room.beam_in("b");
    assert_eq!(room.evaluate("a", "energy is conserved").score, 1.0);
    assert_eq!(room.evaluate("b", "energy is conserved").score, 1.0);
}

#[test]
fn unrelated_answers_of_the_right_shape_score_nothing() {
    let lesson = conservation_lesson();
    let q = &lesson.questions[0];
    let gibberish = "purple elephants enjoy quiet, they rarely sing or dance loudly";
    assert_eq!(score(q, gibberish), 0.0);
    assert!(score(q, "energy is not conserved") < 0.5);
}

#[test]
fn concepts_are_whole_words() {
    let mut q = TutorQuestion::new("Can it?", "no");
    q.intended.require_concept("no");
    let e = q.evaluate(
        &TutorResponse::new("I know nothing"),
        &MeaningSpace::new(8, DistanceMetric::Cosine),
    );
    assert!(e.concepts_present.is_empty(), "{:?}", e.concepts_present);
}

#[test]
fn the_model_answer_to_question_four_is_correct() {
    let lesson = conservation_lesson();
    let got = score(
        &lesson.questions[3],
        "No, energy cannot be destroyed, only transformed.",
    );
    assert_eq!(got, 1.0);
}

#[test]
fn non_ascii_prompts_and_number_words_do_not_break() {
    let q = TutorQuestion::new("Énergie né?", "nan");
    assert!(score(&q, "inf").is_finite());
    assert!(TutorResponse::new("nan inf")
        .features
        .iter()
        .all(|f| f.is_finite()));
    assert_eq!(TutorResponse::new("a").features.len(), 7);
    assert_eq!(IntendedAnswer::new("a").features.len(), 7);
}
