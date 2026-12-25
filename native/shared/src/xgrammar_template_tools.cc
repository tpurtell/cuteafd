#include "xgrammar_template_tools.h"
#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>

namespace xgrammar {
namespace {
const std::string kText = "template_text";
const TemplateToolForm kForms[] = {
    {static_cast<JSONFormat>(9), "qwen_lines", "<parameter=", ">\n", "\n</parameter>\n", "</parameter>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(10), "qwen_lines_python", "<parameter=", ">\n", "\n</parameter>\n", "</parameter>", true, false, ", ", ": "},
    {static_cast<JSONFormat>(11), "qwen_joined", "<parameter=", ">", "</parameter>", "</parameter>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(12), "glm", "<arg_key>", "</arg_key><arg_value>", "</arg_value>", "</arg_value>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(13), "ling", "<arg_key>", "</arg_key>\n<arg_value>", "</arg_value>\n", "</arg_value>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(14), "ernie", "<parameter name=\"", "\">", "</parameter>", "</parameter>", false, false, ", ", ": "},
    {static_cast<JSONFormat>(15), "kimi", "<|open|>argument key=\"", "\" type=\"", "<|close|>argument<|sep|>", "<|close|>", false, true, ",", ":"},
};
const TemplateToolForm& Form(JSONFormat format) {
  for (const auto& form : kForms) if (form.format == format) return form;
  throw std::invalid_argument("unknown template tool form");
}
std::string Literal(const std::string& text) { return EBNFScriptCreator::Str(text); }
// The characters of UTF-8 text.
std::vector<std::string> Characters(const std::string& text) {
  std::vector<std::string> characters;
  for (char byte : text) {
    if ((byte & 0xC0) == 0x80) characters.back() += byte;
    else characters.emplace_back(1, byte);
  }
  return characters;
}
}  // namespace

const TemplateToolForm* FindTemplateToolForm(const std::string& style) {
  for (const auto& form : kForms) if (style == form.style) return &form;
  return nullptr;
}
std::string CloseEmptyAlternative(std::string body, const std::string& empty) {
  if (body.size() >= 2 && body.compare(body.size() - 2, 2, "| ") == 0) body += empty;
  return body;
}
std::string SeparateItems(std::string grammar, const std::string& item) {
  const std::string wide = "\", \"", own = "\"" + item + "\"";
  for (size_t at = 0; (at = grammar.find(wide, at)) != std::string::npos; at += own.size()) grammar.replace(at, wide.size(), own);
  return grammar;
}

std::string ExcludeFromStrings(std::string grammar, const std::vector<std::string>& markers) {
  const std::string text = "basic_string_sub", other = "[^\\0-\\x1f\\\"\\\\\\r\\n";
  const std::string end = "\"\\\"\"", escape = "\"\\\\\" basic_escape " + text;
  const std::string body = "(" + end + " | " + other + "] " + text + " | " + escape + ")";
  const size_t at = grammar.find(body);
  if (at == std::string::npos) throw std::logic_error("pinned XGrammar JSON string rule has changed");
  const size_t line = grammar.find('\n', at);
  const std::string lookahead = grammar.substr(at + body.size(), line - at - body.size());
  // One rule for each beginning of a marker that the text may end with.
  std::map<std::string, std::string> rules{{"", text}};
  std::set<std::string> characters;
  for (const auto& marker : markers) {
    std::string beginning;
    for (const auto& character : Characters(marker)) {
      if (!beginning.empty()) rules.emplace(beginning, "marker_text_" + std::to_string(rules.size()));
      beginning += character;
      characters.insert(character);
    }
  }
  auto rule = [&](const std::string& beginning) {
    std::string others = other, continued;
    for (const auto& character : characters) {
      auto suffix = beginning + character;
      while (rules.count(suffix) == 0 && std::find(markers.begin(), markers.end(), suffix) == markers.end())
        suffix.erase(0, Characters(suffix).front().size());
      if (suffix.empty()) continue;
      others += character;
      if (auto next = rules.find(suffix); next != rules.end()) continued += " | " + Literal(character) + " " + next->second;
    }
    return "(" + end + " | " + others + "] " + text + continued + " | " + escape + ")" + lookahead;
  };
  std::string added;
  for (const auto& [beginning, name] : rules) if (!beginning.empty()) added += "\n" + name + " ::= " + rule(beginning);
  return grammar.replace(at, line - at, rule("") + added);
}

// The upstream format only selects a wrapper; this class writes its own.
TemplateToolCallingConverter::TemplateToolCallingConverter(RefResolver resolver, JSONFormat format)
    : XMLToolCallingConverter(std::nullopt, std::make_pair(std::string(Form(format).item), std::string(Form(format).pair)),
          false, std::nullopt, resolver, JSONFormat::kQwenXML, false),
      form_(Form(format)), resolver_(std::move(resolver)) {}
void TemplateToolCallingConverter::AddBasicRules() {
  ebnf_script_creator_.AddRule(kText,
      "TagDispatch(loop_after_dispatch=false,excludes=(" + Literal(form_.end_marker) + "))");
  XMLToolCallingConverter::AddBasicRules();
}
std::optional<std::string> TemplateToolCallingConverter::GetCache(const std::string& key) const {
  // Upstream caches its own rules for these at the parameter level.
  if (Outer() && (key == "{}" || key == "{\"type\":\"string\"}" || key == "{\"type\":\"object\"}")) return std::nullopt;
  return XMLToolCallingConverter::GetCache(key);
}
std::string TemplateToolCallingConverter::Typed(const char* type, const std::string& value) const {
  return form_.typed ? Literal(std::string(type) + "\"<|sep|>") + " (" + value + ")" : value;
}
std::string TemplateToolCallingConverter::GenerateInteger(const IntegerSpec& spec, const std::string& name) {
  auto value = XMLToolCallingConverter::GenerateInteger(spec, name);
  return Outer() ? Typed("number", value) : value;
}
std::string TemplateToolCallingConverter::GenerateNumber(const NumberSpec& spec, const std::string& name) {
  auto value = XMLToolCallingConverter::GenerateNumber(spec, name);
  return Outer() ? Typed("number", value) : value;
}
std::string TemplateToolCallingConverter::GenerateString(const StringSpec& spec, const std::string& name) {
  if (!Outer()) return XMLToolCallingConverter::GenerateString(spec, name);
  const bool constrained = spec.format || spec.pattern || spec.min_length != 0 || spec.max_length != -1;
  return Typed("string", constrained ? XMLToolCallingConverter::GenerateString(spec, name) : kText);
}
std::string TemplateToolCallingConverter::GenerateBoolean(const BooleanSpec& spec, const std::string& name) {
  if (!Outer()) return XMLToolCallingConverter::GenerateBoolean(spec, name);
  return Typed("boolean", form_.python ? "\"True\" | \"False\"" : "\"true\" | \"false\"");
}
std::string TemplateToolCallingConverter::GenerateNull(const NullSpec& spec, const std::string& name) {
  if (!Outer()) return XMLToolCallingConverter::GenerateNull(spec, name);
  return Typed("null", form_.python ? "\"None\"" : "\"null\"");
}
std::string TemplateToolCallingConverter::GenerateArray(const ArraySpec& spec, const std::string& name) {
  const bool outer = Outer();
  auto value = XMLToolCallingConverter::GenerateArray(spec, name);
  return outer ? Typed("array", value) : value;
}
std::string TemplateToolCallingConverter::GenerateObject(const ObjectSpec& spec, const std::string& name, bool) {
  const bool outer = Outer();
  auto value = XMLToolCallingConverter::GenerateObject(spec, name);
  // Only a parameter's value has braces here; the arguments themselves have none.
  const bool braces = value.compare(0, 3, "\"{\"") == 0 || value.compare(0, 4, "(\"{\"") == 0;
  return outer && braces ? Typed("object", value) : CloseEmptyAlternative(value, "\"\"");
}
std::string TemplateToolCallingConverter::GenerateAny(const AnySpec& spec, const std::string& name) {
  auto value = XMLToolCallingConverter::GenerateAny(spec, name);
  if (!Outer() || value == "xml_object") return value;
  if (!form_.typed) return kText + " | " + kBasicArray + " | " + kBasicObject;
  return EBNFScriptCreator::Or({Typed("string", kText), Typed("number", kBasicNumber), Typed("boolean", kBasicBoolean),
      Typed("null", kBasicNull), Typed("array", kBasicArray), Typed("object", kBasicObject)});
}
std::string TemplateToolCallingConverter::GenerateConst(const ConstSpec& spec, const std::string& name) {
  if (!Outer()) return XMLToolCallingConverter::GenerateConst(spec, name);
  picojson::value value;
  if (!picojson::parse(value, spec.json_value).empty()) throw std::invalid_argument("invalid tool constant");
  if (value.is<std::string>()) return Typed("string", Literal(value.get<std::string>()));
  if (value.is<bool>()) {
    const bool truth = value.get<bool>();
    return Typed("boolean", form_.python ? (truth ? "\"True\"" : "\"False\"") : (truth ? "\"true\"" : "\"false\""));
  }
  if (value.is<picojson::null>()) return GenerateNull({}, name);
  const char* type = value.is<picojson::array>() ? "array" : value.is<picojson::object>() ? "object" : "number";
  return Typed(type, Literal(spec.json_value));
}
std::string TemplateToolCallingConverter::GenerateEnum(const EnumSpec& spec, const std::string& name) {
  if (!Outer()) return XMLToolCallingConverter::GenerateEnum(spec, name);
  std::vector<std::string> alternatives;
  for (const auto& value : spec.json_values) alternatives.push_back("(" + GenerateConst({value}, name) + ")");
  return EBNFScriptCreator::Or(alternatives);
}
std::string TemplateToolCallingConverter::GenerateRef(const RefSpec& spec, const std::string&) {
  // A reference reads differently as a parameter and inside JSON.
  const auto key = (Outer() ? "parameter:" : "json:") + spec.uri;
  if (auto found = refs_.find(key); found != refs_.end()) return found->second;
  auto name = ebnf_script_creator_.AllocateRuleName("template_ref");
  refs_[key] = name;
  auto body = GenerateFromSpec(resolver_(spec.uri, name), name);
  ebnf_script_creator_.AddRuleWithAllocatedName(name, body);
  return name;
}
std::string TemplateToolCallingConverter::FormatProperty(const std::string& key, const std::string& value,
    const std::string& name, int64_t index) {
  if (!Outer()) return XMLToolCallingConverter::FormatProperty(key, value, name, index);
  return Literal(form_.open + key + form_.name_end) + " (" + value + ") " + Literal(form_.close);
}
std::string TemplateToolCallingConverter::FormatOtherProperty(const std::string& key, const std::string& value,
    const std::string& name, const std::string& suffix) {
  if (!Outer()) return XMLToolCallingConverter::FormatOtherProperty(key, value, name, suffix);
  return Literal(form_.open) + " " + key + " " + Literal(form_.name_end) + " (" + value + ") " + Literal(form_.close);
}
std::string TemplateToolCallingConverter::NextSeparator(bool end) {
  return Outer() ? "\"\"" : XMLToolCallingConverter::NextSeparator(end);
}
std::string TemplateToolSchemaToEBNF(const TemplateToolForm& form, const picojson::value& schema, bool strict) {
  auto grammar = JSONSchemaToEBNF(schema, false, std::nullopt, std::nullopt, strict, std::nullopt, form.format, false);
  return ExcludeFromStrings(SeparateItems(std::move(grammar), form.item), {form.end_marker});
}
}  // namespace xgrammar
