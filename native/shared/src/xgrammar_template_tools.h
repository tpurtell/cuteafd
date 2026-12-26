#pragma once
#include "json_schema_converter_ext.h"
#include <set>

namespace xgrammar {
// The arguments of a tool call exactly as a chat template writes them. The
// upstream XML styles allow any blanks around names and values; a call with
// other blanks is rendered differently in the next prompt, and the prefix
// cache ends there.
struct TemplateToolForm {
  JSONFormat format;
  const char* style;
  const char* open;       // before a parameter's name
  const char* name_end;   // between the name and the value (or its type)
  const char* close;      // after the value, with the break the template adds
  const char* end_marker; // a raw text value cannot contain this
  bool python;            // True, False and None instead of JSON's words
  bool typed;             // the value's JSON type is an attribute (Kimi XTML)
  const char* item;       // between two items of a JSON value
  const char* pair;       // between a key and its value inside JSON
};
const TemplateToolForm* FindTemplateToolForm(const std::string& style);

class TemplateToolCallingConverter : public XMLToolCallingConverter {
 public:
  TemplateToolCallingConverter(RefResolver resolver, JSONFormat format);
 protected:
  void AddBasicRules() override;
  std::optional<std::string> GetCache(const std::string&) const override;
  std::string GenerateInteger(const IntegerSpec&, const std::string&) override;
  std::string GenerateNumber(const NumberSpec&, const std::string&) override;
  std::string GenerateString(const StringSpec&, const std::string&) override;
  std::string GenerateBoolean(const BooleanSpec&, const std::string&) override;
  std::string GenerateNull(const NullSpec&, const std::string&) override;
  std::string GenerateArray(const ArraySpec&, const std::string&) override;
  std::string GenerateObject(const ObjectSpec&, const std::string&, bool = false) override;
  std::string GenerateAny(const AnySpec&, const std::string&) override;
  std::string GenerateConst(const ConstSpec&, const std::string&) override;
  std::string GenerateEnum(const EnumSpec&, const std::string&) override;
  std::string GenerateRef(const RefSpec&, const std::string&) override;
  std::string GenerateAnyOf(const AnyOfSpec&, const std::string&) override;
  std::string GenerateTypeArray(const TypeArraySpec&, const std::string&) override;
  std::string FormatProperty(const std::string&, const std::string&, const std::string&, int64_t) override;
  std::string FormatOtherProperty(const std::string&, const std::string&, const std::string&, const std::string&) override;
  std::string NextSeparator(bool = false) override;
 private:
  const TemplateToolForm& form_;
  RefResolver resolver_;
  std::unordered_map<std::string, std::string> refs_;
  // JSON's words for other values that the parameter admits beside text. A
  // parser reads them as those values, and Python's template would then write
  // `None` for `null`.
  std::set<std::string> reserved_;
  void Reserve(const SchemaSpecPtr& option, std::set<std::string>& seen);
  void ReserveWord(const std::string& json);
  // The options' rules, without a text option that has no text left.
  std::string Union(const std::vector<SchemaSpecPtr>& options, const std::string& name);
  // Whether a parameter, not JSON inside its value, is being written.
  bool Outer() const { return GetKeyPattern() != kBasicString; }
  // Whether the arguments themselves, not a parameter, are being written.
  bool root_ = true;
  std::string Typed(const char* type, const std::string& value) const;
  std::string Name(const std::string& key) const;
};
std::string TemplateToolSchemaToEBNF(const TemplateToolForm& form, const picojson::value& schema, bool strict);

// Upstream leaves the empty alternative of an object without braces and blanks
// blank, which is no valid grammar: write `empty` there.
std::string CloseEmptyAlternative(std::string body, const std::string& empty);

// A string parameter written raw: `text`, the rule for any text without the
// closing `marker`, or what a pattern or else the length (-1: no limit) leaves of it.
// `reserved` texts are left out.
std::string RawText(const std::optional<std::string>& pattern, int shortest, int longest, const std::string& text,
    const std::string& marker, EBNFScriptCreator& script, const std::set<std::string>& reserved = {});
// Longer limits on a raw string's length are counted without a state for each.
constexpr int kCountedExactly = 256;

// `value` as a template's JSON filter writes it; upstream's constants have no
// blanks and 17 digits.
std::string TemplateJSON(const picojson::value& value, const std::string& item, const std::string& pair);

// JSON with the separators a chat template writes and no other blanks.
constexpr auto kTemplateJSON = static_cast<JSONFormat>(16);
class TemplateJSONConverter : public JSONSchemaConverter {
 public:
  TemplateJSONConverter(RefResolver resolver, std::pair<std::string, std::string> separators)
      : JSONSchemaConverter(std::nullopt, separators, false, std::nullopt, std::move(resolver)),
        separators_(std::move(separators)) {}
 protected:
  std::string GenerateConst(const ConstSpec&, const std::string&) override;
  std::string GenerateEnum(const EnumSpec&, const std::string&) override;
 private:
  std::pair<std::string, std::string> separators_;
};

// Keep `markers` out of the strings inside JSON values: a parser that looks for
// the closing tag would cut the value there. A model can still write such text
// with an escape (\u003c).
std::string ExcludeFromStrings(std::string grammar, const std::vector<std::string>& markers);
}  // namespace xgrammar
