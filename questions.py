"""Every question Jev answers about a facility-support email, in one place.

Written once from the label names alone, before looking at any labeled
example, and not tuned against the test set. That makes Jev's lane
zero-shot, like the DSPy baseline. (GEPA, by contrast, learns from the 66
train and 66 val emails.)

Following TypeSafe's guidance: one judgment per question, so the 10
categories (several can be true at once) are 10 separate Nouls, not one
multi-select. Urgency and sentiment each pick exactly one label, so they are
Choices. Code turns the answers into labels (see run_jev.py).
"""

VERSION = "q1"

# A category counts as "in" when its Noul is at least this. The benchmark
# forces a yes/no for every category, so there is no "unsure" band here.
CATEGORY_YES = 0.5


def noul(question, true, false):
    return {"type": "noul", "instructions": question, "criteria": {"true": true, "false": false}}


QUESTIONS = {
    "urgency": {
        "type": "choice",
        "instructions": "How urgent is the request in `message`?",
        "criteria": {
            "low": "A routine request, question or piece of feedback with no time pressure.",
            "medium": "Something that should be handled soon, such as a problem that is disrupting the sender, but nothing unsafe or an emergency.",
            "high": "An emergency, a safety risk or serious damage, or the sender needs action immediately.",
        },
    },
    "sentiment": {
        "type": "choice",
        "instructions": "What is the overall sentiment of the sender of `message`?",
        "criteria": {
            "positive": "The sender is pleased, appreciative or enthusiastic.",
            "neutral": "The sender is matter-of-fact: asking, requesting or informing without strong feeling.",
            "negative": "The sender is unhappy, frustrated, disappointed or angry.",
        },
    },
    "emergency_repair_services": noul(
        "Does `message` ask for an emergency repair?",
        "Something is broken and must be fixed right away, such as a burst pipe, a power outage or a failed heating or cooling system.",
        "Any repair mentioned can wait for a normal appointment, or no repair is requested.",
    ),
    "routine_maintenance_requests": noul(
        "Does `message` ask for routine or scheduled maintenance?",
        "The sender wants regular upkeep, an inspection or a non-urgent repair.",
        "The sender wants no maintenance, or only an emergency repair.",
    ),
    "quality_and_safety_concerns": noul(
        "Does `message` raise a concern about the quality of work or about safety?",
        "The sender points out poor workmanship, a hazard, or a health or safety risk.",
        "The sender is satisfied with the quality of work and mentions no hazard.",
    ),
    "specialized_cleaning_services": noul(
        "Does `message` ask about specialized cleaning, such as deep cleaning, carpets, upholstery, windows or cleaning after an event?",
        "The sender wants cleaning beyond regular janitorial service.",
        "The sender asks for no cleaning, or only for regular cleaning.",
    ),
    "general_inquiries": noul(
        "Is `message` a general question about the company's services, policies or prices?",
        "The sender is asking for information.",
        "The sender reports a problem, books specific work, or gives feedback, without asking for general information.",
    ),
    "sustainability_and_environmental_practices": noul(
        "Does `message` discuss sustainability or environmental practices?",
        "The sender asks about or comments on eco-friendly products, energy use, waste, recycling or other green practices.",
        "Environmental topics don't come up.",
    ),
    "training_and_support_requests": noul(
        "Does `message` ask for training or support for the sender's own staff or team?",
        "The sender wants training sessions, instructions, or help using a system or service.",
        "The sender asks for work to be done for them, with no training or support for their team.",
    ),
    "cleaning_services_scheduling": noul(
        "Does `message` ask to book, reschedule or cancel a cleaning service?",
        "The sender wants to set or change when cleaning happens.",
        "The timing of a cleaning service doesn't come up.",
    ),
    "customer_feedback_and_complaints": noul(
        "Does `message` give feedback or a complaint about service the sender already received?",
        "The sender praises or criticizes work that was already done.",
        "The sender only asks for something new, without commenting on past service.",
    ),
    "facility_management_issues": noul(
        "Does `message` raise an issue with how the facility is run, such as space use, security, access or building systems?",
        "The sender reports a problem with the building's operations or management.",
        "The message is only about cleaning, a specific repair, or a question that doesn't involve running the facility.",
    ),
}


# --- v2: seven questions rewritten after reading the 66 train emails ---
#
# Rule: rewrite any question that was wrong on 8 or more train emails at the
# plain cut-offs. Only the train split was read; val was checked once
# afterwards and test only after that. The other five questions are unchanged.
# What the train emails showed:
# - urgency follows what the sender says ("urgent", "immediate attention"),
#   not how serious the problem is;
# - most emails open with praise, so "feedback", "facility management" and
#   "routine maintenance" fired on ordinary requests;
# - specialized cleaning includes concerns about cleaning products and methods.

VERSION_V2 = "q2"

QUESTIONS_V2 = dict(QUESTIONS)
QUESTIONS_V2.update({
    "urgency": {
        "type": "choice",
        "instructions": "How urgent does the sender of `message` say their request is?",
        "criteria": {
            "low": "The sender asks for information, advice or a change with no time pressure, and nothing is currently going wrong.",
            "medium": "The sender reports a problem or wants work done, such as a visit for something that isn't working right, without calling it urgent.",
            "high": "The sender says the matter is urgent or needs immediate attention, whatever the cause.",
        },
    },
    "sentiment": {
        "type": "choice",
        "instructions": "What is the overall sentiment of the sender of `message` toward ProCare?",
        "criteria": {
            "positive": "Praise, gratitude or enthusiasm for ProCare is a main theme of the message, beyond a polite opening and closing.",
            "neutral": "The sender is mainly asking or requesting something; any compliments are a brief courtesy.",
            "negative": "The sender is unhappy, frustrated, disappointed or worried about ProCare's service.",
        },
    },
    "routine_maintenance_requests": noul(
        "Does `message` ask ProCare to do routine or scheduled maintenance on building systems or equipment, such as heating, cooling, plumbing or electrical?",
        "The sender wants a technician for upkeep, an inspection or a non-urgent repair.",
        "The sender wants cleaning, training, information about services, or an emergency repair.",
    ),
    "quality_and_safety_concerns": noul(
        "Does the sender of `message` say something is unsafe or unhealthy, or that ProCare's work was poor?",
        "The sender raises a hazard, a health risk such as mold or harsh chemicals, or poor quality of work done.",
        "The sender reports a breakdown or requests work without saying that anyone's safety or the quality of past work is at issue.",
    ),
    "specialized_cleaning_services": noul(
        "Does `message` involve cleaning beyond regular janitorial service, or the products and methods ProCare's cleaners use?",
        "The sender requests, asks about or raises a concern about deep, specialized or eco-friendly cleaning, or about cleaning products and methods.",
        "Cleaning doesn't come up, or only the timing of regular cleaning does.",
    ),
    "customer_feedback_and_complaints": noul(
        "Is giving feedback on ProCare's past work, or complaining about it, a main purpose of `message`?",
        "The sender writes to complain, report dissatisfaction, or give feedback on specific work ProCare did.",
        "The sender writes mainly to request, schedule or ask about something; praise or thanks for past service is a courtesy.",
    ),
    "facility_management_issues": noul(
        "Is `message` about facility management itself: running or coordinating a building's operations and services as a whole?",
        "The sender asks about, or has a problem with, how the facility is managed or coordinated, or ProCare's facility management service.",
        "The message is about one repair, maintenance job, cleaning job or safety issue, without raising how the facility is managed overall.",
    ),
})
