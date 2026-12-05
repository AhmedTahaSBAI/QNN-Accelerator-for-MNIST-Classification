library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types_pkg.all;

entity mac is
  port(
    clk           : in  std_logic;
    rst           : in  std_logic;

    clr_acc       : in  std_logic;
    en_mac        : in  std_logic;
    neuron_enable : in std_logic;
    x_mac         : in  signed(7 downto 0);
    input_zero_point : in signed(7 downto 0);
    w             : in  weight_t;
    weight_zero_point : in signed(7 downto 0);
    mac_acc       : out acc_t 
    );
end entity;

architecture rtl of mac is
  signal acc : acc_t;
  signal x_centered : signed(8 downto 0);
  signal w_centered : signed(8 downto 0);
  signal product : signed(17 downto 0);

  attribute use_dsp : string;
  attribute use_dsp of product : signal is "yes";
  attribute use_dsp of acc : signal is "yes";

begin

  x_centered <= resize(x_mac, x_centered'length) -
                resize(input_zero_point, x_centered'length);

  w_centered <= resize(w, w_centered'length) -
                resize(weight_zero_point, w_centered'length);

  product <= x_centered * w_centered;

  process(clk)
  begin
    if rising_edge(clk) then

      if rst = '1' then
        acc <= (others => '0');

      elsif clr_acc = '1' then
        acc <= (others => '0');

      elsif neuron_enable = '1' and en_mac = '1' then
        acc <= acc + resize(product, acc'length);

      

      end if;
    end if;
  end process;

  mac_acc <= acc ;

end architecture;
