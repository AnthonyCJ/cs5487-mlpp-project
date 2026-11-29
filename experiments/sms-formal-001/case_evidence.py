"""Export privacy-screened copies of the predetermined real examples after joint outputs are sealed."""
import re
from collections import defaultdict
from pathlib import Path
from experiment import with_read_audit
from support import OUT, demand, read_csv, read_json, sha_file, utc, write_csv, write_json

# An allowlist makes the display conservative even when a name is entirely lowercase.
# Uncertain words are suppressed; their suppression does not assert that they were personally identifying.
GENERIC = set("""
a about above account actually add after again against ago ah all almost alone already also always am an and
another answer any anything anyway are around as ask asked at away b baby back bad bag bank be because been
before being best better big bill bills birthday bit booked both box boy bring brother but buy by c call called
caller calling calls can cannot cant card cards care cash catch cause chance change chat check checked claim
class clear close code collect collection colour come comes coming company competition complete confirm
congrats congratulations contact content cool cost costs could coupon credit credits customer customers
d daily date day days dear delivery did didn't didnt dinner direct do does doing dollar dollars don don't
done dont down drive e each early eat end enjoy enough enter entry entries even evening ever every everyone
everything exact example exciting exclusive expire expires extra f face family fancy far fast fee fees few
find fine finish finished first for forget form found free freemsg freephone friend friends from full fun
game games get gets getting gift girl give go going gone good got great guess guaranteed guys had half
happy has have haven't having he head hear heard hello help her here hey hi him his hit hold holiday home
hope hoping hot hour hours house how hurry i i'd i'll i'm i've id if ill im important in info information
instead interested into is isn't it it's its itz job join just k keep kind know l land landline last late
later leave left less let lets letter life like line lines link list little live ll local long look looking
lot lots love lovely lucky lunch m made make many may maybe me mean means meet meeting member message
messages messaging might min mind mins minute minutes miss missed missing mobile mobiles mob month months
more morning most move msg msgs much music must my n name near need never new news next nice night no
nobody non nope normal now number numbers o of off offer offers office official oh ok okay old on once
one only open opportunity opt options or order other otherwise our out over own p paid partner part party
pass pay paying payment per person phone pick picture place plan play please pls plus pm point points
pound pounds premium press probably problem prize prizes promo promotion pub put q question quite r rate
rates rather reach read ready real really reason receive received receiving record records reference
remember repeat replied reply request respond response result return reward rewards right ring ringtone
room round run s said same save say says school score see seem seems selected send sending sent service
services set shall share she shopping short should show since sir sister sit situation so some someone
something soon sorry special speak spend sport start stay still stop store street stuff such sure take
talk talking tcs team tell ten terms test text texting texts than thank thanks that that's thats the their
them then there there's these they thing things think this those three thru till time times to today
together tomorrow tone tones tonight too took top total touch town track train travel tried trip true try
trying turn tv two txt txts u uk unlimited until up update upon urgent urgently us use used user usually
v valid very video visit voice voucher vouchers wait waiting walk want wanted wants was watch watching
water way we we'll we're we've week weekend weekly weeks welcome well went were what what's whatever
when where which while who who's whole why will win winner winners winning wins wish with without wk
wkly won wonder wondering work world would wow write x xxx ya yeah year years yes yet you you'll your
you're yours yourself y ur yr an award awarded balance bonus delivery discount first-time network
operator private prize draw redeem service statement subscribe subscription successful unanswered
unclaimed unlocked unsubscribe validated selected opted offer pack msg cost customer service support
itself personal details reply stop line landline manager rate charged charge charging standard reward
last-minute get in touch reading studying food meeting train bus late stupid question chance use club
enjoy gig ticket tickets flight shopping mall only already got anyway mum dad wife husband love match
partner friend marry question story guarantee guaranteed word words quick currently manage heart leave
sometimes thing things sweet night dream dreams reply back free win won txt won't can't i've i'll
offer credit unlimited loan loans proof prizes notification draw draw date valid validly sorry sometime
wk week pay cash download downloaded delivery entry text reply regards vacation buy sell sold
watching film movie chat online send receive sent late just sat outside meet come soon at work
school gonna wanna cut blue red white green black yellow dinner bed sleep thought though thinking
""".lower().split())
TOKEN = re.compile(r"\[(?:URL|contact|number|detail)\]|[A-Za-z]+(?:['’][A-Za-z]+)*|[^\W\d_]+|[0-9]+|\s+|.",re.UNICODE)
ENDPOINT = re.compile(r"(?i)(?:\b(?:https?://|www\.)\S+|\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\b[a-z0-9][\w.-]*\.(?:com|net|org|co|uk|info|biz|tv|me|mobi)\b(?:/\S*)?)")
DIGITS = re.compile(r"(?<![A-Za-z])\+?\d(?:[\d(). /:-]*\d)?|(?<=\w)\d+")
OPAQUE = re.compile(r"(?i)\b(?=\w*[a-z])(?=\w*\d)\w+\b")
STREET=re.compile(r"(?i)\b(?:[a-z'-]+\s+){1,2}(?:street|road|avenue|boulevard|lane|parkway|mall|plaza)\b")
NAMES=re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+|(?:[Cc]all|[Aa]sk|[Mm]eet|[Dd]ear|[Ww]ith)\s+[A-Z][a-z]+)\b")


def redacted(text):
    sanitized=ENDPOINT.sub("[URL]",text)
    sanitized=STREET.sub("[detail]",sanitized)
    sanitized=NAMES.sub("[detail]",sanitized)
    sanitized=OPAQUE.sub("[detail]",sanitized)
    sanitized=DIGITS.sub("[number]",sanitized)
    tokens=[]
    for t in TOKEN.findall(sanitized):
        if t.startswith("[") and t.endswith("]"):
            tokens.append(t)
        elif any(c.isalpha() for c in t):
            tokens.append(t if t.lower().replace("’","'") in GENERIC else "[detail]")
        elif t.isspace():
            tokens.append(" ")
        elif t in ".,!?;:()'\"-£$€&+*/":
            tokens.append(t)
        else:
            tokens.append("[detail]")
    return re.sub(r"(?:\[detail\]\s+){1,}\[detail\]","[detail]","".join(tokens)).strip()


def validate_choices():
    lock=read_json("selection-lock.json")
    rules=lock["case_rules"]
    roles={r["method"]:r["model_id"] for r in lock["roles"] if
           (r["seed"],r["size"],r["role"])==(rules["seed"],rules["size"],"main")}
    members={r["sample_id"]:r for r in read_csv("membership.csv") if r["role"]=="R" and r["is_representative"]=="1"}
    preds=defaultdict(dict)
    for row in read_csv("final-predictions.csv"):
        if row["model_id"] in roles.values():
            preds[row["sample_id"]][row["model_id"]]=row
    eligible=defaultdict(list)
    for sid in sorted(members,key=lambda x:int(members[x]["representative_line"])):
        group=list(preds[sid].values())
        demand(len(group)==3 and len({r["y_true"] for r in group})==1,"Case comparison identities")
        y=group[0]["y_true"]
        labels=[r["y_pred"] for r in group]
        conditions=[y=="spam" and labels.count("ham")==3,y=="ham" and "spam" in labels,
                    len(set(labels))>1,y=="spam" and labels.count("spam")==3,y=="ham" and labels.count("ham")==3]
        for kind,condition in zip(rules["order"],conditions):
            if condition:
                eligible[kind].append(sid)
    rows=read_csv("case-selection.csv")
    coverage={(r["feature_id"],r["sample_id"]):r for r in read_csv("features/coverage-samples.csv") if r["split"]=="R"}
    demand([r["category"] for r in rows]==rules["order"],"Case priority")
    used=set()
    families=set()
    for row in rows:
        todo=eligible[row["category"]]
        remaining=[sid for sid in todo if sid not in used and members[sid]["family_id"] not in families]
        expected=remaining[0] if remaining else ""
        demand(expected==row["sample_id"] and int(row["eligible_total"])==len(todo) and
               int(row["eligible_remaining"])==len(remaining),"Case qualification before text access")
        if expected:
            demand(all(members[expected][field]==row[field] for field in ("family_id","group_id","text_sha256","representative_line")),
                   "Case source identity")
            for method,mid in roles.items():
                prefix=method.lower()+"_"
                original=preds[expected][mid]
                demand(row[prefix+"model_id"]==row[prefix+"run_id"]==mid and row[prefix+"pred"]==original["y_pred"]
                       and float(row[prefix+"score"])==float(original["score"]) and row[prefix+"score_name"]==original["score_name"],
                       "Case model, label or continuous score")
            cov=coverage[row["feature_id"],expected]
            demand(all(row["coverage" if name=="coverage" else "coverage_"+name]==cov[name] for name in
                       ("hit_tokens","total_tokens","coverage","reason","nnz","zero_vector")), "Case coverage")
            used.add(expected)
            families.add(row["family_id"])
    return rows


def main():
    demand(not (OUT/"cases.csv").exists() and not (OUT/"case-readback.json").exists(),"Inspect existing case evidence first")
    log=read_json("evaluation-log.json")
    demand(log["status"]=="predictions_verified" and sha_file("final-predictions.csv")==log["final_predictions_sha256"],
           "Final predictions not yet sealed")
    rows=validate_choices()
    ids=[r["sample_id"] for r in rows if r["sample_id"]]
    # Only the deterministic case identities are admitted by both validate_choices() and the raw reader.
    records=with_read_audit(ids,"cases")
    for r in rows:
        sid=r["sample_id"]
        r["redacted_text"]=redacted(records[sid][1]) if sid else ""
        r["text_input_unmodified"]=1 if sid else ""
        r["redaction_method"]="case_evidence.py generic vocabulary, mask numbers, links and uncertain details" if sid else ""
        if sid:
            demand(records[sid][0]==r["y_true"] and r["redacted_text"] and
                   not re.search(r"\d|@|https?://|www\.",r["redacted_text"],re.I),"Case text/truth/export check")
    write_csv("cases.csv",rows)
    demand(len(read_csv("cases.csv"))==5,"Case readback")
    write_json("case-readback.json",dict(status="passed",checked_utc=utc(),lock_sha256=log["lock_sha256"],
               case_selection_sha256=sha_file("case-selection.csv"),cases_sha256=sha_file("cases.csv"),
               selected_ids=ids,raw_access_log="r-access.csv",code_sha256=sha_file(Path(__file__)),
               method="Recomputed five categories and earliest remaining representative independently before case-only byte-range read; validated labels and exported masked display copies."))
    print(f"Saved {len(ids)} screened case texts; five eligibility records.")


if __name__=="__main__":
    main()

