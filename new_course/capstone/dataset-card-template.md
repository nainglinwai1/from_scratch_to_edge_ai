# Dataset Card Template — Capstone

**Instructions.** Follow the datasheet structure of Gebru et al. (2021) and add the
course's consent, privacy, license, and split fields. Replace `<...>`; keep it
concise (1–2 pages). If a field does not apply, write "not applicable" and say why.

---

# Dataset Card: <dataset name and version>

**Version:** <…> · **Date:** <YYYY-MM-DD> · **Owner:** <name/team> ·
**License:** <license or restriction> · **Contact:** <course/instructor or team>

## 1. Motivation

- **Why was the dataset created?** <task and project; what question it answers.>
- **Who created it and who funded it?** <course project / team / workshop.>
- **Any tasks or applications foreseen?** <classify / detect / count; what is out
  of scope.>

## 2. Composition

- **Instances:** <images; per class counts; total count>.
- **Table:**

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| <class 1> | <n> | <n> | <n> | <n> |
| <class 2> | <n> | <n> | <n> | <n> |
| **Total** | <n> | <n> | <n> | <n> |

- **What each instance represents:** <e.g. one item on the sorting table, cropped
  to a 96×96 square; or one full 640×480 frame with bounding boxes>.
- **Collection conditions:** <camera model/accessory, resolution, lighting sessions,
  location, time period, operator>.
- **Label rules:** <how labels were defined; annotator instructions; how ambiguous
  cases were handled; annotator count/agreement if any>.
- **Missing information / ambiguities:** <e.g. no depth, motion blur, occluded
  items, class overlap>.
- **Is it a sample or complete?** <sample of a larger stream? complete for the
  session?>.
- **Sensitive content:** <people/faces? personal data? hazardous objects?>.

## 3. Collection process

- **How collected:** <camera pipeline, frame extraction rate, storage format>.
- **Who collected it:** <team members; consent obtained; training>.
- **Consent:** <who gave permission; how recorded; scope of use; withdrawal path>.
  **If people appear**, state explicitly that consent was obtained for this use and
  how faces/identifying data are excluded or blurred for any publication.
- **Privacy:** <any names, IDs, faces, or personal data? how minimised? storage and
  retention policy? who can access?>.
- **Ethics review / approval:** <institutional or instructor check if applicable>.
- **Compensation or incentives:** <if any; otherwise "none">.

## 4. Preprocessing / cleaning

- **Cleaning:** <duplicates removed? corrupt frames? counts before/after>.
- **Preprocessing:** <resize, crop, channel order, normalization, augmentation
  (training only)>.
- **Deployment preprocessing contract:** <must match training; mean/std, layout;
  verified numerically with tolerance 1e-5>.
- **Calibration subset:** <count, from training split only, seed/indices, match to
  deployment conditions; link to calibration record>.

## 5. Uses

- **Intended uses:** <train/evaluate the capstone model; benchmark protocol>.
- **Suitable tasks:** <classification/detection under the collected conditions>.
- **Unsuitable tasks:** <other environments, other classes, safety-critical use,
  identifying people, ...>.
- **Risks and harms:** <bias from limited lighting/angles; class imbalance;
  privacy if frames with people are shared>.

## 6. Distribution

- **How distributed:** <kept in the course/project folder; not published without
  approval>.
- **License:** <license for images/annotations; dataset source license; restrictions>.
- **IP:** <who owns the images; third-party content?>.
- **Access conditions:** <approval required; no public release without consent and
  Course Director approval>.
- **Citation / attribution:** <how to credit the dataset and any source data>.

## 7. Maintenance

- **Maintainer:** <who; contact>.
- **Updates:** <how new sessions/classes are added; versioning rule>.
- **Errata:** <known label errors; how to report>.
- **Retention:** <how long raw frames are kept; deletion plan>.
- **Monitoring trigger:** <when to recalibrate/collect more data: lighting change,
  camera change, drift>.

## 8. References

<Datasheet template (Gebru et al., 2021), source dataset licenses, camera/board
documentation, annotation tool documentation.>

---

## Checklist

- [ ] License and source are stated for every component.
- [ ] Consent is explicit and privacy minimisation is described (or "no people
      shown" is stated).
- [ ] Class counts and split counts add up; train/validation/test are disjoint.
- [ ] Test split was never used for training, calibration, or tuning.
- [ ] Label rules and collection conditions are specific enough to reproduce.
- [ ] Calibration subset is from the training split and linked to its record.
- [ ] Unsuitable uses and risks are named.
- [ ] Publication requires approval and is not assumed.
