library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

package types_pkg is

  constant N_INPUT  : integer := 784;
  constant N_HIDDEN : integer := 128;
  constant N_OUTPUT : integer := 10;

  subtype pixel_t  is unsigned(7 downto 0);
  subtype weight_t is signed(7 downto 0);
  subtype bias_t   is signed(31 downto 0);
  subtype acc_t    is signed(31 downto 0);
  subtype act_t    is signed(7 downto 0);

  type pixel_vec_t    is array (0 to N_INPUT-1) of pixel_t;
  type weight_vec_t  is array (0 to N_HIDDEN-1) of weight_t;

  type bias_vec_t  is array (0 to N_HIDDEN-1) of bias_t;

  type act_vec_t     is array (0 to N_HIDDEN-1) of act_t;
  type out_vec_t     is array (0 to N_OUTPUT-1) of act_t;

end package;
