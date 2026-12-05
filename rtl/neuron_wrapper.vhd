library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types_pkg.all;

-- ============================================================
-- Neuron Wrapper
-- ============================================================
-- Connects:
--   - MAC accumulator
--   - Bias adder
--   - ReLU
--   - pre-requantization output selection
-- Controlled by external neuron FSM
-- ============================================================

entity neuron_wrapper is
    port (
        clk            : in  std_logic;
        rst            : in  std_logic;

        ----------------------------------------------------------------
        -- FSM control signals
        ----------------------------------------------------------------
        clr_acc        : in  std_logic;
        en_mac         : in  std_logic;
        bias_en        : in  std_logic;
        relu_en        : in  std_logic;
        use_relu       : in  std_logic;
        neuron_enable  : in  std_logic;

        ----------------------------------------------------------------
        -- Datapath inputs
        ----------------------------------------------------------------
        x              : in  signed(7 downto 0);
        input_zero_point : in signed(7 downto 0);
        w              : in  signed(7 downto 0);
        weight_zero_point : in signed(7 downto 0);
        bias           : in  signed(31 downto 0);

        ----------------------------------------------------------------
        -- Output before shared requantizer
        ----------------------------------------------------------------
        requant_in     : out signed(31 downto 0)
    );
end entity;

architecture rtl of neuron_wrapper is

    ----------------------------------------------------------------
    -- Internal signals
    ----------------------------------------------------------------
    signal mac_acc      : signed(31 downto 0);
    signal bias_out     : signed(31 downto 0);
    signal relu_out     : signed(31 downto 0);
begin

    process(clk)
    begin
        if rising_edge(clk) then
            if use_relu = '1' then
                requant_in <= relu_out;
            else
                requant_in <= bias_out;
            end if;
        end if;
    end process;

    ----------------------------------------------------------------
    -- MAC accumulator
    ----------------------------------------------------------------
    mac_inst : entity work.mac
        port map (
            clk      => clk,
            rst      => rst,
            clr_acc  => clr_acc,
            en_mac   => en_mac,
            neuron_enable => neuron_enable,
            x_mac     => x,
            input_zero_point => input_zero_point,
            w        => w,
            weight_zero_point => weight_zero_point,
            mac_acc  => mac_acc
        );

    ----------------------------------------------------------------
    -- Bias adder
    ----------------------------------------------------------------
    bias_inst : entity work.bias_adder
        port map (
            clk      => clk,
            rst      => rst,
            en       => bias_en,
            neuron_enable => neuron_enable,
            acc_in   => mac_acc,
            bias     => bias,
            acc_out  => bias_out
        );

    ----------------------------------------------------------------
    -- ReLU
    ----------------------------------------------------------------
    relu_inst : entity work.relu
        port map (
            clk      =>  clk,
            rst      =>  rst,
            relu_en  =>  relu_en,
            neuron_enable => neuron_enable,
            x_relu   =>  bias_out,
            y_relu   =>  relu_out
        );

end architecture;
