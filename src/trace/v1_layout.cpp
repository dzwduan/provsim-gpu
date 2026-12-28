#include "trace/v1_layout.h"

namespace nvarchsim {
namespace trace {
namespace v1 {

bool fixed_payload_length(std::uint8_t length_class, std::size_t* length_out) {
  switch (length_class) {
    case kClassEmpty:
      *length_out = 0;
      return true;
    case kClassFour:
      *length_out = 4;
      return true;
    case kClassEight:
      *length_out = 8;
      return true;
    case kClassSixteen:
      *length_out = 16;
      return true;
    case kClassTwentyEight:
      *length_out = 28;
      return true;
    case kClassFortyEight:
      *length_out = 48;
      return true;
    default:
      // Class 6 is variable and 7 and above are reserved. Both are the caller's
      // to distinguish, because one is a shape and the other is a rejection.
      return false;
  }
}

bool class_of_type(std::uint8_t type, std::uint8_t* class_out) {
  switch (type) {
    case kTypeLaunchBegin:
      *class_out = kClassFortyEight;
      return true;
    case kTypeLaunchEnd:
      *class_out = kClassFour;
      return true;
    case kTypeContextSelect:
      // Class 4, which is what the s.4.4 table gives; v1_layout.h states why it
      // cannot be class 3 and where its trailing reserved bytes come from.
      *class_out = kClassTwentyEight;
      return true;
    case kTypeInstruction:
      *class_out = kClassVariable;
      return true;
    case kTypeMemcpyHtoD:
    case kTypeMemcpyDtoH:
      *class_out = kClassSixteen;
      return true;
    case kTypeSpinloopOperand:
      *class_out = kClassVariable;
      return true;
    default:
      return false;
  }
}

bool variable_shape_of_type(std::uint8_t type, std::size_t* fixed_out, std::size_t* element_out) {
  switch (type) {
    case kTypeInstruction:
      *fixed_out = kInstructionRecordFixed;
      *element_out = kAddressElementSize;
      return true;
    case kTypeSpinloopOperand:
      *fixed_out = kSpinloopRecordFixed;
      *element_out = kOperandElementSize;
      return true;
    default:
      return false;
  }
}

}  // namespace v1
}  // namespace trace
}  // namespace nvarchsim
